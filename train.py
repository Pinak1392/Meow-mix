"""
MeowMix Training Script
Full training loop with checkpoint/resume, early stopping, and TensorBoard logging.
"""

# Suppress oneDNN warnings
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import json
import glob
from datetime import datetime
from tqdm import tqdm

import config
from UNet_Diffusion_MeowMix_Model import MeowMixDiffusionModel
from Augmentations import CatSoundsAugmentationGenerator
from DatasetLoader import UnsupervisedDataset, audio_loader


def initialize_training():
    """Initialize device, model, optimizer, and TensorBoard writer."""
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")
    
    # Generate run name at training start time (not at import time)
    run_name = f"meowmix_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    tensorboard_log_dir = os.path.join(config.LOG_DIR, run_name)
    os.makedirs(tensorboard_log_dir, exist_ok=True)
    
    # Initialize model
    model = MeowMixDiffusionModel(device=device, use_ddim=config.USE_DDIM, num_inference_steps=config.NUM_INFERENCE_STEPS)
    model.train()
    
    # Initialize optimizer
    optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    # Initialize TensorBoard writer
    writer = SummaryWriter(tensorboard_log_dir)
    print(f"TensorBoard logs: {tensorboard_log_dir}")
    
    return device, model, optimizer, writer, tensorboard_log_dir


def load_checkpoint(model, optimizer, device):
    """
    Check for existing checkpoints and load the latest one.
    Returns: (model, optimizer, start_step, start_epoch, best_val_loss, patience_counter, metadata)
    If no checkpoint found, returns initial values.
    """
    # Look for checkpoint_best.pt first (best model by validation loss)
    best_checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "checkpoint_best.pt")
    
    # Otherwise look for latest checkpoint_step_*.pt
    step_checkpoints = sorted(glob.glob(os.path.join(config.CHECKPOINT_DIR, "checkpoint_step_*.pt")))
    latest_step_checkpoint = step_checkpoints[-1] if step_checkpoints else None
    
    # Try to load checkpoint_best.pt if it exists (for resuming training)
    checkpoint_to_load = None
    if latest_step_checkpoint:
        checkpoint_to_load = latest_step_checkpoint
    
    if checkpoint_to_load and os.path.exists(checkpoint_to_load):
        print(f"Loading checkpoint: {checkpoint_to_load}")
        checkpoint = torch.load(checkpoint_to_load, map_location=device)
        
        model.unet.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        start_step = checkpoint.get("step", 0)
        start_epoch = checkpoint.get("epoch", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        patience_counter = checkpoint.get("patience", 0)
        
        print(f"Resuming from checkpoint: step {start_step}, epoch {start_epoch}, best_val_loss={best_val_loss:.6f}")
        return model, optimizer, start_step, start_epoch, best_val_loss, patience_counter
    else:
        print("Starting fresh training (no checkpoint found)")
        return model, optimizer, 0, 0, float("inf"), 0


def save_checkpoint(model, optimizer, step, epoch, best_val_loss, patience_counter, is_best=False):
    """Save checkpoint to disk."""
    checkpoint = {
        "model_state_dict": model.unet.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "patience": patience_counter,
    }
    
    # Save step checkpoint
    step_checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"checkpoint_step_{step}.pt")
    torch.save(checkpoint, step_checkpoint_path)
    
    # Save best checkpoint if improved
    if is_best:
        best_checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "checkpoint_best.pt")
        torch.save(checkpoint, best_checkpoint_path)
        print(f"✓ Saved best checkpoint: {best_checkpoint_path}")


def save_metadata(epoch, step, best_val_loss, patience_counter, train_losses, val_losses):
    """Save training metadata to JSON."""
    metadata = {
        "epoch": epoch,
        "step": step,
        "best_val_loss": best_val_loss,
        "patience": patience_counter,
        "timestamp": datetime.now().isoformat(),
        "train_losses": train_losses[-100:],  # keep last 100
        "val_losses": val_losses,
    }
    
    log_path = os.path.join(config.CHECKPOINT_DIR, "training_log.json")
    with open(log_path, "w") as f:
        json.dump(metadata, f, indent=2)


def create_dataloader():
    """Create single dataloader for training and validation."""
    # Load base dataset
    catsounds = UnsupervisedDataset(
        config.DATASET_DIR,
        audio_loader,
        sample_rate=config.SAMPLE_RATE
    )
    
    # Create augmented dataset (infinite generator)
    augmented_dataset = CatSoundsAugmentationGenerator(
        catsounds,
        segment_length=config.SEGMENT_LENGTH,
        sample_rate=config.SAMPLE_RATE
    )
    
    # Create single dataloader for both training and validation
    # Since data is dynamically generated, no need for separate loaders
    loader = DataLoader(
        augmented_dataset,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    
    return loader


def validation_loop(model, loader_iterator, device, writer, global_step):
    """Run validation on val_steps batches."""
    model.eval()
    val_losses = []
    
    with torch.no_grad():
        for step_val in range(config.VAL_STEPS):
            batch = next(loader_iterator)
            f0, energy, residual = batch
            
            # Move to device and cast to float32 (fix dtype mismatch)
            f0 = f0.float().to(device)
            energy = energy.float().to(device)
            residual = residual.float().to(device)
            
            # Compute loss
            loss = model.training_step(residual, f0, energy)
            val_losses.append(loss.item())
    
    avg_val_loss = sum(val_losses) / len(val_losses)
    writer.add_scalar("val_loss", avg_val_loss, global_step)
    
    model.train()
    return avg_val_loss


def train():
    """Main training loop."""
    device, model, optimizer, writer, tensorboard_log_dir = initialize_training()
    loader = create_dataloader()
    
    # Load checkpoint if exists
    model, optimizer, start_step, start_epoch, best_val_loss, patience_counter = load_checkpoint(
        model, optimizer, device
    )
    
    train_losses = []
    val_losses = []
    
    global_step = start_step
    accumulation_counter = 0
    
    # Create single iterator for entire training
    data_iterator = iter(loader)
    
    print(f"\nStarting training: max_epochs={config.MAX_EPOCHS}, patience={config.PATIENCE}")
    print(f"Steps per epoch: {config.STEPS_PER_EPOCH}, Val steps: {config.VAL_STEPS}")
    print(f"Gradient accumulation: {config.GRADIENT_ACCUMULATION_STEPS} steps (effective batch_size={config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS})")
    print("=" * 60)
    
    try:
        for epoch in range(start_epoch, config.MAX_EPOCHS):
            # Training loop for this epoch
            
            for step_in_epoch in range(config.STEPS_PER_EPOCH):
                # Get batch
                batch = next(data_iterator)
                f0, energy, residual = batch
                
                # Move to device and cast to float32 (fix dtype mismatch)
                f0 = f0.float().to(device)
                energy = energy.float().to(device)
                residual = residual.float().to(device)
                
                # Forward pass
                loss = model.training_step(residual, f0, energy)
                
                # Scale loss by accumulation steps
                scaled_loss = loss / config.GRADIENT_ACCUMULATION_STEPS
                
                # Backward pass
                scaled_loss.backward()
                
                train_losses.append(loss.item())
                accumulation_counter += 1
                
                # Optimizer step every N accumulation steps
                if accumulation_counter % config.GRADIENT_ACCUMULATION_STEPS == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    accumulation_counter = 0
                
                global_step += 1
                
                # Log every N steps
                if (step_in_epoch + 1) % config.LOG_INTERVAL == 0:
                    avg_loss = sum(train_losses[-config.LOG_INTERVAL:]) / config.LOG_INTERVAL
                    writer.add_scalar("train_loss", avg_loss, global_step)
                    print(f"Epoch {epoch + 1}/{config.MAX_EPOCHS} | Step {step_in_epoch + 1}/{config.STEPS_PER_EPOCH} | Train Loss: {avg_loss:.6f}")
                
                # Save checkpoint every N steps
                if global_step % config.SAVE_INTERVAL == 0:
                    save_checkpoint(model, optimizer, global_step, epoch, best_val_loss, patience_counter)
            
            # Validation at end of epoch
            print(f"\n[Epoch {epoch + 1}] Running validation...")
            avg_val_loss = validation_loop(model, data_iterator, device, writer, global_step)
            val_losses.append(avg_val_loss)
            
            # Early stopping logic
            if avg_val_loss < best_val_loss:
                print(f"✓ Validation improved! Best loss: {avg_val_loss:.6f} (was {best_val_loss:.6f})")
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best checkpoint
                save_checkpoint(model, optimizer, global_step, epoch, best_val_loss, patience_counter, is_best=True)
            else:
                patience_counter += 1
                print(f"✗ Validation loss did not improve. Patience: {patience_counter}/{config.PATIENCE}")
                
                if patience_counter >= config.PATIENCE:
                    print(f"\n{'=' * 60}")
                    print("Training stopped: validation loss stagnated for 10 epochs")
                    print(f"{'=' * 60}\n")
                    break
            
            # Save metadata
            save_metadata(epoch, global_step, best_val_loss, patience_counter, train_losses, val_losses)
            print()
    
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    
    # Final summary
    print("\n" + "=" * 60)
    print("Training Complete")
    print("=" * 60)
    print(f"Final epoch: {epoch + 1}/{config.MAX_EPOCHS}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Total steps: {global_step}")
    print(f"Stopping reason: {'Early stopping' if patience_counter >= config.PATIENCE else 'Max epochs reached' if epoch + 1 >= config.MAX_EPOCHS else 'Interrupted'}")
    print(f"Best checkpoint: {os.path.join(config.CHECKPOINT_DIR, 'checkpoint_best.pt')}")
    print(f"TensorBoard logs: {tensorboard_log_dir}")
    print("To view TensorBoard: tensorboard --logdir=runs --port=6006")
    print("=" * 60 + "\n")
    
    writer.close()


if __name__ == "__main__":
    train()

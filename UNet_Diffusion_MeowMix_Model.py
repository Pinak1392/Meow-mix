import torch
import torch.nn as nn
from diffusers import UNet2DConditionModel, DDIMScheduler, DDPMScheduler
import numpy as np
from typing import Tuple, Optional
import config


class MeowMixDiffusionModel:
    """
    Diffusion model for generating cat sound residual spectrograms.
    
    Conditioning: f0 (fundamental frequency) and energy, each 90 parameters (one per time frame)
    Input/Output: Residual spectrogram 513x90 (frequency bins x time frames for 3-second clips)
    """
    
    def __init__(
        self,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        use_ddim: bool = True,
        num_inference_steps: int = 50,
    ):
        self.device = device
        self.use_ddim = use_ddim
        self.num_inference_steps = num_inference_steps
        
        # Spectrogram dimensions
        self.freq_bins = 513  # frequency bins from STFT (n_fft/2 + 1)
        self.time_frames = config.TIME_FRAMES  # Use config value (94 for 3-second clips)
        
        # Initialize UNet2DConditionModel with cross-attention conditioning
        # Input: residual spectrogram (1 channel)
        # Conditioning: f0 and energy concatenated (2 * TIME_FRAMES)
        # Output: predicted residual (1 channel)
        self.conditioning_dim_full = config.TIME_FRAMES * 2  # Concatenate f0 and energy (94*2 = 188)
        
        self.unet = UNet2DConditionModel(
            sample_size=(self.freq_bins, self.time_frames),
            in_channels=1,  # only residual spectrogram
            out_channels=1,  # predicted residual
            layers_per_block=2,
            block_out_channels=(64, 128, 256),  # reduced from (128, 256, 512) for memory constraints   
            down_block_types=(
                "DownBlock2D",
                "DownBlock2D",
                "DownBlock2D",
            ),
            up_block_types=(
                "UpBlock2D",
                "UpBlock2D",
                "UpBlock2D",
            ),
            attention_head_dim=8,
            cross_attention_dim=self.conditioning_dim_full,  # 180-dim conditioning (f0 + energy)
        ).to(device)
        
        # Initialize scheduler
        if use_ddim:
            self.scheduler = DDIMScheduler(
                num_train_timesteps=1000,
                beta_schedule="scaled_linear",
                beta_start=0.0001,
                beta_end=0.02,
                clip_sample=False,
            )
        else:
            self.scheduler = DDPMScheduler(
                num_train_timesteps=1000,
                beta_schedule="scaled_linear",
                beta_start=0.0001,
                beta_end=0.02,
                clip_sample=False,
            )
    
    def prepare_conditioning(
        self,
        f0: torch.Tensor,
        energy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Combine f0 and energy into conditioning context for cross-attention.
        Concatenates f0 and energy into a single vector for cross-attention.
        
        Args:
            f0: (batch_size, 94) fundamental frequency values
            energy: (batch_size, 94) energy values
        
        Returns:
            Conditioning context: (batch_size, 1, 188) for cross-attention
        """
        # Concatenate f0 and energy along feature dimension: (batch, 94+94=188)
        conditioning = torch.cat([f0, energy], dim=-1)  # (batch, 188)
        # Add sequence dimension for cross-attention: (batch, 1, 188)
        conditioning = conditioning.unsqueeze(1)
        
        return conditioning
    
    def forward(
        self,
        noisy_residual: torch.Tensor,
        timesteps: torch.Tensor,
        f0: torch.Tensor,
        energy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through the diffusion model with cross-attention conditioning.
        
        Args:
            noisy_residual: (batch_size, 1, 513, 90) noisy residual spectrogram
            timesteps: (batch_size,) diffusion timesteps
            f0: (batch_size, 90) fundamental frequencies
            energy: (batch_size, 90) energy values
        
        Returns:
            Predicted residual: (batch_size, 1, 513, 90)
        """
        # Prepare conditioning
        encoder_hidden_states = self.prepare_conditioning(f0, energy)  # (batch, 1, 180)
        
        # Cast conditioning to same dtype as model (handle float64 from numpy)
        encoder_hidden_states = encoder_hidden_states.to(noisy_residual.dtype)
        
        # UNet forward pass with cross-attention conditioning
        output = self.unet(
            noisy_residual,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
        ).sample
        
        return output
    
    def add_noise(
        self,
        residual: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Add noise to residual according to the schedule at given timesteps.
        
        Args:
            residual: (batch_size, 1, 513, 313) clean residual
            timesteps: (batch_size,) timestep indices
        
        Returns:
            Tuple of (noisy_residual, noise)
        """
        noise = torch.randn_like(residual)
        
        # Get noise schedule values for the given timesteps
        alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device)
        sqrt_alpha_prod = torch.sqrt(alphas_cumprod[timesteps]).view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_prod = torch.sqrt(1 - alphas_cumprod[timesteps]).view(-1, 1, 1, 1)
        
        noisy_residual = sqrt_alpha_prod * residual + sqrt_one_minus_alpha_prod * noise
        
        return noisy_residual, noise
    
    def training_step(
        self,
        residual: torch.Tensor,
        f0: torch.Tensor,
        energy: torch.Tensor,
    ) -> torch.Tensor:
        """
        Single training step.
        
        Args:
            residual: (batch_size, 1, 513, 90) clean residual
            f0: (batch_size, 90) fundamental frequencies
            energy: (batch_size, 90) energy values
        
        Returns:
            Loss value
        """
        batch_size = residual.shape[0]
        
        # Sample random timesteps
        timesteps = torch.randint(
            0, self.scheduler.config.num_train_timesteps,
            (batch_size,), device=self.device
        )
        
        # Add noise to residual
        noisy_residual, noise = self.add_noise(residual, timesteps)
        
        # Predict noise
        predicted_noise = self.forward(noisy_residual, timesteps, f0, energy)
        
        # MSE loss
        loss = nn.functional.mse_loss(predicted_noise, noise)
        
        return loss
    
    @torch.no_grad()
    def sample(
        self,
        f0: torch.Tensor,
        energy: torch.Tensor,
        shape: Tuple[int, int, int] = (1, 1, 513, 94),
    ) -> torch.Tensor:
        """
        Generate a residual spectrogram using DDIM or DDPM sampling.
        
        Args:
            f0: (batch_size, 94) fundamental frequencies
            energy: (batch_size, 94) energy values
            shape: Output shape (batch_size, channels, freq_bins, time_frames)
        
        Returns:
            Generated residual: (batch_size, 1, 513, 94)
        """
        batch_size = f0.shape[0]
        
        # Initialize with pure noise
        residual = torch.randn(shape, device=self.device)
        
        # Set timesteps
        self.scheduler.set_timesteps(self.num_inference_steps)
        
        for timestep in self.scheduler.timesteps:
            # Expand timestep to batch size
            timesteps = torch.full((batch_size,), timestep, device=self.device, dtype=torch.long)
            
            # Predict noise
            noise_pred = self.forward(residual, timesteps, f0, energy)
            
            # Step with scheduler
            residual = self.scheduler.step(
                noise_pred,
                timestep,
                residual,
            ).prev_sample
        
        return residual
    
    def to(self, device: torch.device) -> "MeowMixDiffusionModel":
        """Move model to device."""
        self.device = device
        self.unet = self.unet.to(device)
        return self
    
    def train(self):
        """Set model to training mode."""
        self.unet.train()
    
    def eval(self):
        """Set model to evaluation mode."""
        self.unet.eval()
    
    def parameters(self):
        """Return model parameters for optimizer."""
        return self.unet.parameters()


if __name__ == "__main__":
    # Test the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = MeowMixDiffusionModel(device=device, use_ddim=True)
    
    # Create dummy batch
    batch_size = 4
    residual = torch.randn(batch_size, 1, 513, 94, device=device)
    f0 = torch.randn(batch_size, 94, device=device)
    energy = torch.randn(batch_size, 94, device=device)
    
    # Test training step
    model.train()
    loss = model.training_step(residual, f0, energy)
    print(f"Training loss: {loss.item():.4f}")
    
    # Test sampling
    model.eval()
    generated = model.sample(f0, energy, shape=(batch_size, 1, 513, 94))
    print(f"Generated residual shape: {generated.shape}")

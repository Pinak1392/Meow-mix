"""
MeowMix Training Configuration
Centralized settings for data, model, training loop, and checkpointing.
"""

import os
from datetime import datetime

# ==================== Dataset ====================
DATASET_DIR = "CatSoundsDataset"
SAMPLE_RATE = 8000  # Hz
SEGMENT_LENGTH = 3.0  # seconds (reduced from 10 for better GPU memory utilization)

# ==================== STFT ====================
N_FFT = 1024
HOP_LENGTH = 256

# ==================== Model ====================
FREQ_BINS = 513  # n_fft/2 + 1
TIME_FRAMES = 94  # For 3 seconds: 1 + (24000 - 1024) // 256 = 94
CONDITIONING_DIM = 94  # f0 and energy dimensionality (same as TIME_FRAMES)
USE_DDIM = True
NUM_INFERENCE_STEPS = 50  # for sampling during inference

# ==================== Training ====================
BATCH_SIZE = 8  # RTX 4060 8GB can only fit batch_size=2 (uses ~7.4GB VRAM)
LEARNING_RATE = 1e-1
NUM_WORKERS = 8
PIN_MEMORY = True

# ==================== Loop Structure ====================
STEPS_PER_EPOCH = 500  # 1 epoch = 500 training steps
VAL_STEPS = 50  # validation steps per epoch (100 * 2 = 200 validation samples)
LOG_INTERVAL = 10  # log metrics every N training steps

# ==================== Gradient Accumulation ====================
GRADIENT_ACCUMULATION_STEPS = 10  # accumulate gradients over N steps (simulates batch_size=20)

# ==================== Early Stopping ====================
PATIENCE = 3  # stop if validation loss doesn't improve for N epochs
MAX_EPOCHS = 20  # safety upper bound on training

# ==================== Checkpointing ====================
CHECKPOINT_DIR = "checkpoints"
SAVE_INTERVAL = 500  # save checkpoint every N training steps
# Create checkpoint directory if it doesn't exist
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ==================== TensorBoard ====================
LOG_DIR = "runs"
# Run name is generated at training start time (in initialize_training)
RUN_NAME = None  # Set at training start
TENSORBOARD_LOG_DIR = None  # Set at training start
os.makedirs(LOG_DIR, exist_ok=True)

# ==================== Device ====================
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

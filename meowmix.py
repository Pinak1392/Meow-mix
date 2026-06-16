import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from diffusers import DDPMScheduler, UNet2DModel
from matplotlib import pyplot as plt
from tqdm.auto import tqdm
from Augmentations import CatSoundsAugmentationGenerator
from DatasetLoader import UnsupervisedDataset, audio_loader
import soundfile as sf
import librosa
import numpy as np
from itertools import islice

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

catsounds = UnsupervisedDataset("CatSoundsDataset", audio_loader, sample_rate=8000)
dataset = CatSoundsAugmentationGenerator(catsounds, segment_length=3, sample_rate=8000)
dataloader = DataLoader(dataset, batch_size=16)

num_batches = 10

for batch in tqdm(islice(dataloader, num_batches)):
    f0_batch, energy_batch, residual_batch = batch
    print(f"f0_batch shape: {f0_batch.shape}")
    print(f"energy_batch shape: {energy_batch.shape}")
    print(f"residual_batch shape: {residual_batch.shape}")

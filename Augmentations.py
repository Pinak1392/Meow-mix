import numpy as np
import librosa
import torch
from torch.utils.data import Dataset, IterableDataset
from typing import Tuple, List
from PureTone import extract_pure_tone_features
import config

class CatSoundsAugmentationGenerator(IterableDataset):
    def __init__(self, dataset: Dataset, segment_length: float = None, sample_rate: int = 8000):
        """
        Generator for augmented cat sound clips.
        
        Args:
            dataset: CatSoundsDataset to sample from
            segment_length: Target length in seconds (default from config)
            sample_rate: Audio sample rate in Hz - Catsounds is 8 kHz so I use that as default
        """
        self.dataset = dataset
        self.segment_length = segment_length if segment_length is not None else config.SEGMENT_LENGTH
        self.sample_rate = sample_rate
        self.segment_samples = int(self.segment_length * self.sample_rate)
    
    def pitch_shift(self, audio: np.ndarray, n_steps: int) -> np.ndarray:
        """Shift pitch by n_steps semitones."""
        return librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=n_steps)
    
    def generate_silence(self, duration_samples: int) -> np.ndarray:
        """Generate a period of silence."""
        return np.zeros(duration_samples)
    
    def generate_clip(self) -> Tuple[np.ndarray, int]:
        """
        Generate a single augmented clip.
        Sometimes includes periods of silence for diversity.
        
        Returns:
            Tuple of (audio_array, sample_rate)
        """
        audio_buffer = []
        current_length = 0
        
        while current_length < self.segment_samples:
            
            if current_length >= self.segment_samples:
                break
            
            remaining_space = self.segment_samples - current_length
            
            # 20% chance of adding silence instead of a cat sound
            if np.random.random() < 0.2:
                # Add silence of varying length
                if remaining_space < 0.2 * self.sample_rate:  # If less than 0.2 seconds left, fill the rest with silence
                    silence_length = remaining_space
                else:
                    silence_length = np.random.randint(int(0.2 * self.sample_rate), 
                                                       int(min(0.8 * self.sample_rate, remaining_space)))
                silence = self.generate_silence(silence_length)
                audio_buffer.append(silence)
                current_length += silence_length
            else:
                # Sample random cat sound
                idx = np.random.randint(0, len(self.dataset))
                cat_audio, sr = self.dataset[idx]
                
                # Convert to numpy if needed
                if isinstance(cat_audio, torch.Tensor):
                    cat_audio = cat_audio.numpy()
                
                # Random pitch shift (-12 to +12 semitones)
                pitch_steps = np.random.randint(-12, 13)
                cat_audio = self.pitch_shift(cat_audio, pitch_steps)

                start = np.random.randint(0, len(cat_audio)//2)
                end = np.random.randint(len(cat_audio)//2, len(cat_audio))
                cat_audio = cat_audio[start:end]
                
                # Randomly chop start or end
                if len(cat_audio) > remaining_space:
                    # Need to chop the sound
                    chop_type = np.random.choice(['start', 'end', 'both'])
                    if chop_type == 'start':
                        cat_audio = cat_audio[:remaining_space]
                    elif chop_type == 'end':
                        cat_audio = cat_audio[-remaining_space:]
                    else:  # both
                        start_chop = np.random.randint(0, len(cat_audio) - remaining_space)
                        cat_audio = cat_audio[start_chop:start_chop + remaining_space]
                
                audio_buffer.append(cat_audio)
                current_length += len(cat_audio)
        
        # Concatenate all audio
        full_audio = np.concatenate(audio_buffer)
        
        # Crop to exact segment length
        if len(full_audio) > self.segment_samples:
            start_idx = np.random.randint(0, len(full_audio) - self.segment_samples)
            full_audio = full_audio[start_idx:start_idx + self.segment_samples]
        elif len(full_audio) < self.segment_samples:
            # Pad with zeros if needed
            pad_length = self.segment_samples - len(full_audio)
            full_audio = np.pad(full_audio, (0, pad_length), mode='constant')
        
        return full_audio, self.sample_rate
    
    def __call__(self):
        """Generator that yields augmented clips indefinitely."""
        while True:
            audio_clip, sr = self.generate_clip()
            D = librosa.stft(audio_clip, n_fft=1024, hop_length=256)
            S = np.abs(D)
            f0, energy, pure_spectrogram, residual = extract_pure_tone_features(S, sr, audio_clip)
            
            # Convert to tensors with float32 dtype (avoids dtype mismatch in model)
            f0_tensor = torch.from_numpy(f0).float()
            energy_tensor = torch.from_numpy(energy).float()
            residual_tensor = torch.from_numpy(residual[np.newaxis, :, :]).float()
            
            yield f0_tensor, energy_tensor, residual_tensor

    def __iter__(self):
        return self()
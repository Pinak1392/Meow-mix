"""
MeowMix Inference Module
Generates residual spectrograms for audio input and reconstructs full audio.
Handles variable-length audio by padding/splitting into 10-second chunks.
"""

import torch
import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
import config
from UNet_Diffusion_MeowMix_Model import MeowMixDiffusionModel
from PureTone import extract_pure_tone_features


class MeowMixInference:
    def __init__(self, checkpoint_path=None, device=None):
        """
        Initialize inference engine with trained model.
        
        Args:
            checkpoint_path: Path to checkpoint. If None, uses latest best checkpoint.
            device: torch.device. If None, uses config.DEVICE
        """
        self.device = device or torch.device(config.DEVICE)
        
        # Determine checkpoint path
        if checkpoint_path is None:
            checkpoint_path = Path(config.CHECKPOINT_DIR) / "checkpoint_best.pt"
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"No checkpoint found at {checkpoint_path}. "
                    f"Please train the model first: python train.py"
                )
        
        self.checkpoint_path = checkpoint_path
        
        # Load model
        print(f"Loading model from: {checkpoint_path}")
        self.model = MeowMixDiffusionModel(device=self.device, use_ddim=True, num_inference_steps=50)
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.unet.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        
        print(f"Model loaded successfully. Using device: {self.device}")
        
        # Configuration
        self.sr = config.SAMPLE_RATE  # 8000 Hz
        self.segment_length = config.SEGMENT_LENGTH  # 3 seconds
        self.n_fft = config.N_FFT  # 1024
        self.hop_length = config.HOP_LENGTH  # 256
        self.target_samples = int(self.segment_length * self.sr)  # 24000 samples for 3 seconds
    
    def _pad_audio(self, audio):
        """Pad audio to target length if shorter than 10 seconds."""
        if len(audio) < self.target_samples:
            pad_length = self.target_samples - len(audio)
            audio = np.pad(audio, (0, pad_length), mode='constant')
        return audio
    
    def _split_audio(self, audio):
        """Split audio into 10-second chunks, padding the last one if needed."""
        chunks = []
        for i in range(0, len(audio), self.target_samples):
            chunk = audio[i:i + self.target_samples]
            if len(chunk) < self.target_samples:
                chunk = self._pad_audio(chunk)
            chunks.append(chunk)
        return chunks
    
    def _extract_features(self, audio_chunk):
        """
        Extract f0, energy, and pure tone spectrogram from audio chunk.
        
        Args:
            audio_chunk: (80000,) numpy array
        
        Returns:
            f0: (94,) numpy array
            energy: (94,) numpy array
            pure_spectrogram: (513, 94) numpy array
        """
        # Compute spectrogram
        D = librosa.stft(audio_chunk, n_fft=self.n_fft, hop_length=self.hop_length)
        S = np.abs(D)
        
        # Extract features
        f0, energy, pure_spectrogram, _ = extract_pure_tone_features(
            S, self.sr, audio_chunk,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            fmin=50,
            fmax=2000
        )
        
        return f0, energy, pure_spectrogram, D
    
    def _generate_residual(self, f0, energy):
        """
        Generate predicted residual spectrogram using the model.
        
        Args:
            f0: (94,) numpy array
            energy: (94,) numpy array
        
        Returns:
            residual: (513, 94) numpy array
        """
        # Convert to tensors and ensure float32 dtype
        f0_tensor = torch.from_numpy(f0).float().unsqueeze(0).to(self.device)  # (1, 90)
        energy_tensor = torch.from_numpy(energy).float().unsqueeze(0).to(self.device)  # (1, 90)
        
        # Generate residual via model sampling
        with torch.no_grad():
            predicted_residual = self.model.sample(
                f0_tensor,
                energy_tensor,
                shape=(1, 1, 513, 94)
            )
        
        # Convert to numpy: (1, 1, 513, 94) → (513, 94)
        residual = predicted_residual.squeeze().cpu().numpy()
        
        return residual
    
    def _reconstruct_audio(self, pure_spectrogram, predicted_residual, D_original):
        """
        Reconstruct audio from pure tone spectrogram and residual.
        
        Args:
            pure_spectrogram: (513, 94) log spectrogram of pure tone
            predicted_residual: (513, 94) log residual
            D_original: (513, 94) original complex STFT
        
        Returns:
            audio: (80000,) numpy array
        """
        # Reconstruct log magnitude spectrogram
        reconstructed_log = pure_spectrogram + predicted_residual
        reconstructed_mag = np.exp(reconstructed_log)
        
        # Combine with phase from original
        D_recon = reconstructed_mag * np.exp(1j * np.angle(D_original))
        
        # Inverse STFT
        audio = librosa.istft(D_recon, hop_length=self.hop_length)
        
        return audio
    
    def process_chunk(self, audio_chunk):
        """
        Process a single audio chunk end-to-end.
        
        Args:
            audio_chunk: (80000,) numpy array
        
        Returns:
            reconstructed_audio: (80000,) or shorter numpy array
        """
        # Extract features
        f0, energy, pure_spectrogram, D_original = self._extract_features(audio_chunk)
        
        # Generate residual
        predicted_residual = self._generate_residual(f0, energy)
        
        # Reconstruct audio
        reconstructed_audio = self._reconstruct_audio(pure_spectrogram, predicted_residual, D_original)
        
        return reconstructed_audio
    
    def process_audio(self, audio_path, output_path=None):
        """
        Process audio file end-to-end.
        
        Args:
            audio_path: Path to input audio file
            output_path: Path to save reconstructed audio. If None, uses input_reconstructed.wav
        
        Returns:
            audio: Reconstructed audio as numpy array (trimmed to original length)
        """
        # Load audio
        print(f"Loading audio: {audio_path}")
        audio, sr = librosa.load(audio_path, sr=self.sr)
        original_length = len(audio)  # Store original length before any padding
        print(f"Audio loaded: {original_length} samples ({original_length / self.sr:.2f} seconds)")
        
        # Handle different audio lengths
        if len(audio) <= self.target_samples:
            # Single chunk - pad if needed
            if len(audio) < self.target_samples:
                print(f"Audio length < 3 seconds. Padding to {self.segment_length}s...")
                audio = self._pad_audio(audio)
            chunks = [audio]
        else:
            # Multiple chunks
            print(f"Audio length > 3 seconds. Splitting into {(len(audio) + self.target_samples - 1) // self.target_samples} chunks...")
            chunks = self._split_audio(audio)
        
        # Process each chunk
        reconstructed_chunks = []
        for i, chunk in enumerate(chunks):
            print(f"Processing chunk {i + 1}/{len(chunks)}...")
            reconstructed_chunk = self.process_chunk(chunk)
            reconstructed_chunks.append(reconstructed_chunk)
        
        # Combine chunks
        reconstructed_audio = np.concatenate(reconstructed_chunks)
        
        # Trim to original length (remove padding if any)
        reconstructed_audio = reconstructed_audio[:original_length]
        print(f"Reconstruction complete: {len(reconstructed_audio)} samples ({len(reconstructed_audio) / self.sr:.2f} seconds)")
        
        # Save output
        if output_path is None:
            input_path = Path(audio_path)
            output_path = input_path.parent / f"{input_path.stem}_reconstructed.wav"
        
        output_path = str(output_path)
        sf.write(output_path, reconstructed_audio, self.sr)
        print(f"Saved: {output_path}")
        
        return reconstructed_audio


def main():
    """Example usage of inference module."""
    import argparse
    
    parser = argparse.ArgumentParser(description="MeowMix Inference")
    parser.add_argument("audio_path", help="Path to input audio file")
    parser.add_argument("-o", "--output", help="Path to save reconstructed audio (optional)")
    parser.add_argument("-c", "--checkpoint", help="Path to checkpoint (optional, uses best by default)")
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = MeowMixInference(checkpoint_path=args.checkpoint)
    
    # Process audio
    inference.process_audio(args.audio_path, args.output)


if __name__ == "__main__":
    main()

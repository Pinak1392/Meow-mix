import librosa
import numpy as np
import soundfile as sf


def extract_pure_tone_features(
    S,
    sr,
    y,
    n_fft=1024,
    hop_length=256,
    fmin=50,
    fmax=2000,
):
    # Logarithmic spectrogram for better visualization and processing
    S_log = np.log(S + 1e-6)

    # Estimate fundamental frequency (f0) using the YIN algorithm
    f0 = librosa.yin(y, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop_length)

    # Compute energy (RMS) for each frame
    rms = librosa.feature.rms(S=S, frame_length=n_fft, hop_length=hop_length)[0]
    energy = np.log(rms + 1e-6)

    # Generate pure tone spectrogram based on estimated f0
    pure_audio = np.zeros_like(y)
    for i, freq in enumerate(f0):
        start = i * hop_length
        end = start + hop_length
        if end > len(y):
            break

        t = np.arange(end - start) / sr
        pure_audio[start:end] = np.sin(2 * np.pi * freq * t)

    # Compute spectrogram of the pure tone
    D_pure = librosa.stft(pure_audio, n_fft=n_fft, hop_length=hop_length)
    S_pure_log = np.log(np.abs(D_pure) + 1e-6)

    # Compute residual by subtracting pure tone spectrogram from original spectrogram
    residual = S_log - S_pure_log

    # f0: (n_frames,) array of fundamental frequencies: Input to the model
    # energy: (n_bins, n_frames) array of energy values: Input to the model
    # S_pure_log: (n_bins, n_frames) array of pure tone spectrogram: Needed for reconstructing the end output audio from the model's predicted residual
    # residual: (n_bins, n_frames) array of residual spectrogram: Target for the model
    return f0, energy, S_pure_log, residual


if __name__ == "__main__":
    audio_path = "CatSoundsDataset/B_ANI01_MC_FN_SIM01_101.wav"
    # Load audio and sample rate
    y, sr = librosa.load(audio_path)
    n_fft = 1024
    hop_length = 256


    # Compute spectrogram
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    S = np.abs(D)

    f0, energy, pure_spectrogram, residual = extract_pure_tone_features(S, sr, y, n_fft=n_fft, hop_length=hop_length)

    print("energy shape:", energy.shape)
    print("f0 shape:", f0.shape)
    print("pure_spectrogram shape:", pure_spectrogram.shape)
    print("residual shape:", residual.shape)
    # np.save("f0.npy", f0)
    # np.save("energy.npy", energy)
    # np.save("pure_spectrogram.npy", pure_spectrogram)
    # np.save("residual.npy", residual)

    reconstructed_log = pure_spectrogram + residual
    reconstructed_mag = np.exp(reconstructed_log)

    residual_mag = np.exp(residual)
    pure_mag = np.exp(pure_spectrogram)

    D_recon = reconstructed_mag * np.exp(1j * np.angle(D))
    residual_recon = residual_mag * np.exp(1j * np.angle(D))
    pure_recon = pure_mag * np.exp(1j * np.angle(D))

    y_recon = librosa.istft(D_recon, hop_length=hop_length)
    residual_audio = librosa.istft(residual_recon, hop_length=hop_length)
    pure_audio_recon = librosa.istft(pure_recon, hop_length=hop_length)

    sf.write("reconstructed.wav", y_recon, sr)
    sf.write("residual.wav", residual_audio, sr)
    sf.write("pure_reconstructed.wav", pure_audio_recon, sr)
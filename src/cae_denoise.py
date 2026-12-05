from dataclasses import dataclass
from typing import List

import numpy as np
import torch

from audio_io import compute_stft, synthesize_istft
from model_cae import SpectrogramCAE


@dataclass
class DenoiseResult:
    audio: np.ndarray
    normalized_magnitude: np.ndarray
    soft_mask: np.ndarray
    cleaned_magnitude: np.ndarray
    raw_magnitude: np.ndarray


def _window_starts(length: int, patch_size: int, step: int) -> List[int]:
    starts = set(range(0, length - patch_size + 1, step))
    starts.add(length - patch_size)
    return sorted(starts)


def compute_soft_mask(
    residual: np.ndarray,
    gain: float = 20.0,
    bias: float = 0.24,
) -> np.ndarray:
    mask = 1.0 / (1.0 + np.exp(-gain * (residual - bias)))
    return np.clip(mask, 0.0, 1.0)


def denoise_waveform(
    audio: np.ndarray,
    checkpoint_path: str = "checkpoints/noise_model.pt",
    patch_size: int = 128,
    gain: float = 20.0,
    bias: float = 0.24,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> DenoiseResult:
    if patch_size < 2:
        raise ValueError(f"patch_size must be at least 2; got {patch_size}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running denoising on device: {device}")
    model = SpectrogramCAE().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    raw_magnitude, normalized_magnitude, phase = compute_stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    num_bins, num_frames = normalized_magnitude.shape
    if num_bins < patch_size or num_frames < patch_size:
        raise ValueError(
            f"Spectrogram dimensions must be at least {patch_size}x{patch_size}; "
            f"got {normalized_magnitude.shape}"
        )

    reconstructed_noise = np.zeros_like(normalized_magnitude, dtype=np.float32)
    overlap_counts = np.zeros_like(normalized_magnitude, dtype=np.float32)
    step = patch_size // 2

    with torch.no_grad():
        for f in _window_starts(num_bins, patch_size, step):
            for t in _window_starts(num_frames, patch_size, step):
                patch = normalized_magnitude[f:f + patch_size, t:t + patch_size]
                patch_tensor = (
                    torch.from_numpy(patch)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .float()
                    .to(device)
                )
                reconstructed_patch = model(patch_tensor).squeeze().cpu().numpy()

                reconstructed_noise[f:f + patch_size, t:t + patch_size] += reconstructed_patch
                overlap_counts[f:f + patch_size, t:t + patch_size] += 1.0

    covered = overlap_counts > 0
    reconstructed_noise[covered] /= overlap_counts[covered]
    reconstructed_noise[~covered] = np.median(normalized_magnitude)

    residual = np.maximum(0.0, normalized_magnitude - reconstructed_noise)
    soft_mask = compute_soft_mask(residual, gain=gain, bias=bias)
    cleaned_magnitude = raw_magnitude * soft_mask
    denoised_audio = synthesize_istft(
        cleaned_magnitude,
        phase,
        hop_length=hop_length,
    )

    return DenoiseResult(
        audio=denoised_audio[:len(audio)],
        raw_magnitude=raw_magnitude,
        normalized_magnitude=normalized_magnitude,
        soft_mask=soft_mask,
        cleaned_magnitude=cleaned_magnitude,
    )

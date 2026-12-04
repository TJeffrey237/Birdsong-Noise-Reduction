from pathlib import Path

from audio_io import compute_stft
from audio_io import load_standard_audio

from spectral_gate import spectral_gate
from wavelet_threshold import epanechnikov_shrink
from model_cae import SpectrogramCAE

from eval_metrics import SSIM
from eval_metrics import apply_gaussian_noise
from eval_metrics import similarity_plot

from plot import compare_spectrograms
from plot import compare_similarity

def main():
    input_path = 'data/raw/xeno_canto/Song_Sparrow/XC1197888 - Song Sparrow - Melospiza melodia.wav'

    if not Path(input_path).is_file():
        raise FileNotFoundError("Input file does not exist.")

    # Load initial audio track
    audio, sr = load_standard_audio(input_path)
    # Apply additive noise to compare denoising techniques against initial
    noisy_audio = apply_gaussian_noise(audio)

    # Apply baseline denoising techniques to get back the denoised audio tracks
    spectral_gate_denoised_audio = spectral_gate(noisy_audio, sr)
    wavelet_shrinkage_denoised_audio = epanechnikov_shrink(noisy_audio)

    # Get 2D time/frequency spectrograms using STFT
    _, raw_spec, _ = compute_stft(audio)
    _, noisy_spec, _ = compute_stft(noisy_audio)
    _, spectral_gate_spec, _ = compute_stft(spectral_gate_denoised_audio)
    _, wavelet_shrinkage_spec, _ = compute_stft(wavelet_shrinkage_denoised_audio)

    # Allocate 2D Convolutional Autoencoder model
    model = SpectrogramCAE()
    # TODO: Get denoised output from the model

    # Compute similarity
    basis_similarity, basis_similarity_map = SSIM(raw_spec, noisy_spec)
    spectral_gate_similarity, spectral_gate_similarity_map = SSIM(raw_spec, spectral_gate_spec)
    wavelet_shrinkage_similarity, wavelet_shrinkage_similarity_map = SSIM(raw_spec, wavelet_shrinkage_spec)
    # TODO: compute similarity between the autoencoders' denoised representation and the raw spectrogram

    # Compare spectrograms to a shared plot
    compare_spectrograms(
        spectrograms=[
            raw_spec,
            noisy_spec,
            spectral_gate_spec,
            wavelet_shrinkage_spec
        ],
        titles=[
            "Original",
            "Noisy",
            "Spectral Gate",
            "Wavelet Shrinkage"
        ]
    )

    # Compare similarity maps to a shared plot
    compare_similarity(
        similarity_maps=[
            basis_similarity_map,
            spectral_gate_similarity_map,
            wavelet_shrinkage_similarity_map
        ],
        similarities=[
            basis_similarity,
            spectral_gate_similarity,
            wavelet_shrinkage_similarity
        ],
        titles=[
            "Original",
            "Spectral Gate",
            "Wavelet Shrinkage"
        ]
    )

    print("End of program.")

if __name__ == "__main__":
    main()
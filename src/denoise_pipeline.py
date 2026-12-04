"""
THIS IS YOUR MAIN FILE FOR RUNNING THE MODEL
NEEDS: 
    AN INPUT AUDIO FILE (.wav, .mp3) PATH
    TRAINING CHECKPOINT (.pt) INSIDE CHECKPOINTS DIRECTORY
OUTPUTS:
    DENOISED .wav FILE IN OUTPUTS DIR
    SPECTROGRAM VISUALS IN OUTPUTS DR
"""

import os
import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt
from audio_io import load_standard_audio
from cae_denoise import denoise_waveform

def denoise_audio(
    input_audio_path: str,
    output_audio_path: str,
    checkpoint_path: str = "checkpoints/noise_model.pt",
    gain: float = 20.0,
    bias: float = 0.24,
    patch_size: int = 128,
    save_plot: bool = True,
    plot_path: str = "outputs/denoising_plot.png"
):
    # load the audio
    y, sr = load_standard_audio(input_audio_path, target_sr = 32000)
    result = denoise_waveform(
        y,
        checkpoint_path=checkpoint_path,
        patch_size=patch_size,
        gain=gain,
        bias=bias,
    )
    y_clean = result.audio
    mag_norm = result.normalized_magnitude
    soft_mask = result.soft_mask

    clean_mag_db = librosa.amplitude_to_db(result.cleaned_magnitude, ref = np.max)
    clean_mag_vis = (clean_mag_db - clean_mag_db.min()) / (clean_mag_db.max() - clean_mag_db.min() + 1e-8)

    # save the denoised .wav file
    os.makedirs(os.path.dirname(output_audio_path) or ".", exist_ok = True)
    sf.write(output_audio_path, y_clean, sr)
    print(f"Saved output audio file to: {output_audio_path}")

    # save and export the plot
    if save_plot:
        os.makedirs(os.path.dirname(plot_path) or ".", exist_ok=True)
        fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True, sharey=True)

        axs[0].imshow(mag_norm, origin="lower", aspect="auto", cmap="magma")
        axs[0].set_title("1. Raw Noisy Spectrogram")

        axs[1].imshow(soft_mask, origin="lower", aspect="auto", cmap="viridis")
        axs[1].set_title("2. Computed 2D Soft Transmission Mask [0.0, 1.0]")

        axs[2].imshow(clean_mag_vis, origin="lower", aspect="auto", cmap="magma")
        axs[2].set_title("3. Denoised Magnitude Spectrogram (Cleaned)")

        for ax in axs:
            ax.set_ylabel("Frequency Bins")
        axs[2].set_xlabel("Time Frames")

        plt.tight_layout()
        plt.savefig(plot_path, dpi=200)
        plt.close()
        print(f"Comparison spectrogram plot saved to: {plot_path}")

if __name__ == "__main__":
    # set this for which audio file you want to use
    test_input = "data/raw/xeno_canto/American_Robin/XC999808 - American Robin - Turdus migratorius.mp3"
    test_output = "outputs/denoised_test_bird.wav"

    if os.path.exists(test_input):
        denoise_audio(test_input, test_output)
    else:
        print(f"Error: Invalid input file path.")
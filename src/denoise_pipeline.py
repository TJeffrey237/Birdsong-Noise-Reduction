from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
import matplotlib.pyplot as plt

from audio_io import load_standard_audio
from cae_denoise import denoise_waveform
from train import DEFAULT_EPOCHS, train as train_model
from benchmarking import main as run_benchmark


DEFAULT_CHECKPOINT = "checkpoints/noise_model.pt"
OUTPUT_AUDIO_PATH = "outputs/denoised_audio.wav"
OUTPUT_PLOT_PATH = "outputs/denoising_plot.png"
DEFAULT_BENCHMARK_INPUT = (
    "data/raw/xeno_canto/Song_Sparrow/"
    "XC1197888 - Song Sparrow - Melospiza melodia.wav"
)


def denoise_audio(
    input_audio_path: str,
    gain: float = 20.0,
    bias: float = 0.24,
    patch_size: int = 128,
):
    # load the audio
    y, sr = load_standard_audio(input_audio_path, target_sr = 32000)
    result = denoise_waveform(
        y,
        checkpoint_path=DEFAULT_CHECKPOINT,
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
    sf.write(OUTPUT_AUDIO_PATH, y_clean, sr)
    print(f"Saved output audio file to: {OUTPUT_AUDIO_PATH}")

    # save and export the plot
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
    plt.savefig(OUTPUT_PLOT_PATH, dpi=200)
    plt.close()
    print(f"Comparison spectrogram plot saved to: {OUTPUT_PLOT_PATH}")

def _checkpoint_available() -> bool:
    if Path(DEFAULT_CHECKPOINT).is_file():
        return True
    print(
        f"Error: {DEFAULT_CHECKPOINT} is missing. "
        "Train the CAE model first by selecting option 2."
    )
    return False

def _run_denoise_mode() -> None:
    if not _checkpoint_available():
        return

    input_audio_path = input("Input audio file path: ").strip()
    if not input_audio_path:
        print("An input audio file path is required.")
        return

    if not Path(input_audio_path).is_file():
        print(f"Input audio file does not exist: {input_audio_path}")
        return

    denoise_audio(input_audio_path)

def _run_train_mode() -> None:
    epoch_input = input(f"Epoch count [{DEFAULT_EPOCHS}]: ").strip()
    try:
        epochs = int(epoch_input) if epoch_input else DEFAULT_EPOCHS
    except ValueError:
        print("Epoch count must be a positive whole number.")
        return

    if epochs < 1:
        print("Epoch count must be a positive whole number.")
        return

    train_model(epochs=epochs)

def _run_benchmark_mode() -> None:
    if not _checkpoint_available():
        return

    input_audio_path = input(
        f"Clean reference audio path [{DEFAULT_BENCHMARK_INPUT}]: "
    ).strip() or DEFAULT_BENCHMARK_INPUT
    if not Path(input_audio_path).is_file():
        raise FileNotFoundError(
            f"Benchmark input file does not exist: {input_audio_path}"
        )

    run_benchmark(input_path=input_audio_path)

def main() -> None:
    print("Welcome to the Birdsong Noise Reduction pipeline!")

    while True:
        print("\nSelect a mode:")
        print("  1. Denoise audio")
        print("  2. Train CAE noise model")
        print("  3. Run comparative benchmark")
        print("  Q. Quit")
        choice = input("Mode: ").strip().lower()

        if choice == "1":
            _run_denoise_mode()
        elif choice == "2":
            _run_train_mode()
        elif choice == "3":
            _run_benchmark_mode()
        elif choice in {"q", "quit", "exit"}:
            print("Goodbye.")
            return
        else:
            print("Invalid choice. Select 1, 2, 3, or Q.")

if __name__ == "__main__":
    main()

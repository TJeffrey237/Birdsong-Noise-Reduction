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
    soft_mask = result.soft_mask

    # Save the denoised .wav file
    sf.write(OUTPUT_AUDIO_PATH, y_clean, sr)
    print(f"Saved output audio file to: {OUTPUT_AUDIO_PATH}")

    # Use a single shared peak reference so 0 dB means the exact same energy in both panels
    shared_ref = float(np.max(result.raw_magnitude))
    raw_mag_db = librosa.amplitude_to_db(result.raw_magnitude, ref=shared_ref, top_db=80.0)
    clean_mag_db = librosa.amplitude_to_db(result.cleaned_magnitude, ref=shared_ref, top_db=80.0)

    # Save and export the 3-panel plot
    fig, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=True, sharey=True)

    im0 = axs[0].imshow(raw_mag_db, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)
    axs[0].set_title("1. Raw Noisy Spectrogram")
    fig.colorbar(im0, ax=axs[0], format="%+2.0f dB", pad=0.015).set_label("Energy (dBFS)")

    im1 = axs[1].imshow(soft_mask, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    axs[1].set_title("2. Computed 2D Soft Transmission Mask [0.0, 1.0]")
    fig.colorbar(im1, ax=axs[1], format="%.2f", pad=0.015).set_label("Transmission Gain")

    im2 = axs[2].imshow(clean_mag_db, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)
    axs[2].set_title("3. Denoised Magnitude Spectrogram (Cleaned)")
    fig.colorbar(im2, ax=axs[2], format="%+2.0f dB", pad=0.015).set_label("Energy (dBFS)")

    # Label Y-axis in kHz (for sr=32000, n_fft=2048 -> 15.625 Hz/bin)
    khz_ticks = [0, 4000, 8000, 12000, 16000]
    bin_ticks = [f / (32000 / 2048) for f in khz_ticks]
    for ax in axs:
        ax.set_yticks(bin_ticks)
        ax.set_yticklabels(["0", "4", "8", "12", "16"])
        ax.set_ylabel("Frequency (kHz)")

    axs[2].set_xlabel("Time Frames")
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT_PATH, dpi=200, bbox_inches="tight")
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

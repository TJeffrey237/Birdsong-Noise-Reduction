from pathlib import Path

from audio_io import compute_stft
from audio_io import load_standard_audio

from spectral_gate import spectral_gate
from wavelet_threshold import epanechnikov_shrink
from model_cae import SpectrogramCAE

from eval_metrics import SSIM
from eval_metrics import apply_gaussian_noise

def main():
    input_path = 'data/raw/xeno_canto/Song_Sparrow/XC1197888 - Song Sparrow - Melospiza melodia.wav'

    if not Path(input_path).is_file():
        raise FileNotFoundError("Input file does not exist.")

    # Load initial audio track
    audio, sr = load_standard_audio(input_path)
    # Apply additive noise to compare denoising techniques against initial
    noisy_audio = apply_gaussian_noise(audio)

    print(audio)
    print(noisy_audio)

    print("End of program.")

if __name__ == "__main__":
    main()
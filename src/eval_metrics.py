import numpy as np
from skimage.metrics import structural_similarity as ssim
from audio_io import compute_stft
from audio_io import load_standard_audio

def SSIM(audio1, audio2):
    """
    SSIM measures the similarity between two images by structural characteristics,
    instead of pixel-by-pixel differences.

    Audio files will be translated into the Time/Frequency domain using an STFT to
    create the image to test.

    Args:
        audio1 (np.ndarray): First audio signal to compare.
        audio2 (np.ndarray): Second audio signal to compare.
    """

    # Defensive input logic

    # Convert to time/frequency domain using STFT
    _, spec1, _ = compute_stft(audio1)
    _, spec2, _ = compute_stft(audio2)

    print(spec1)
    print(spec2)

    # Compute similarity by structural similarity index (SSIM)
    similarity = ssim(spec1, spec2, data_range=spec1.max() - spec1.min())

    return similarity

if __name__ == "__main__":

    # Test on same audio file to ensure SSIM returns 1
    audio1_path = 'data/raw/xeno_canto/Song_Sparrow/XC1021071 - Song Sparrow - Melospiza melodia.wav'
    audio2_path = 'data/raw/xeno_canto/Song_Sparrow/XC1021071 - Song Sparrow - Melospiza melodia.wav'

    audio1, _ = load_standard_audio(audio1_path)
    audio2, _ = load_standard_audio(audio2_path)

    print(audio1)
    print(audio2)

    similarity = SSIM(audio1, audio2)
    print(similarity)
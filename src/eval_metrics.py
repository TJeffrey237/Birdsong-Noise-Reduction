import numpy as np
from skimage.metrics import structural_similarity as ssim
from audio_io import compute_stft
from audio_io import load_standard_audio
import matplotlib.pyplot as plt

def SSIM(spec1, spec2):
    """
    SSIM measures the similarity between two images by structural characteristics,
    instead of pixel-by-pixel differences.

    Assumes that spectograms 2D time/frequency have already been created
    with the compute_stft function.

    Args:
        spec1 (np.ndarray): First time/frequency spectogram to compare.
        spec2 (np.ndarray): Second time/frequency spectogram to compare.
    """

    # Enforce same shape inputs
    if spec1.shape != spec2.shape:
        raise ValueError(
            f"Spectrogram dimensions do not match: "
            f"{spec1.shape} vs {spec2.shape}"
        )

    # Enforce time/frequency dimensionality
    if spec1.ndim != 2:
        raise ValueError("SSIM expects two-dimensional spectrograms.")

    # Compute similarity by structural similarity index (SSIM)
    similarity, similarity_map = ssim(spec1, spec2, data_range=1.0, full=True)

    return similarity, similarity_map

def similarity_plot(similarity_map, write_to_path=None, show=True):
    """
    Function to create a plot for the similarity between two spectrograms.

    Args:
        similarity_map (np.ndarray): The similarity map for two spectrograms.
        write_to (str, optional): Path to write a plot to, leave as None for no write logic.
        show (Bool, optional): Flag for displa
    """
    import os

    fig, axes = plt.subplots(1, 1, figsize=(5, 5))

    # SSIM values range from -1 to 1 (or 0 to 1 for similar images)
    im = axes.imshow(similarity_map, cmap="viridis", vmin=0, vmax=1)
    axes.set_title(f"SSIM Map (Mean: {similarity:.4f})")
    axes.axis("off")

    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04)
    plt.tight_layout()

    if write_to_path is not None:
        directory = os.path.dirname(write_to_path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        fig.savefig(write_to_path, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)

def apply_noise(img):
    """
    Take in a time/frequency image and return a copy with noise.
    """
    noise = np.ones_like(img) * 0.2 * (img.max() - img.min())   # change range to be 1 ?
    rng = np.random.default_rng()
    noise[rng.random(size=noise.shape) > 0.5] *= -1

    return noise

if __name__ == "__main__":

    # Path to original recorded noisy audio
    track_path = 'data/raw/xeno_canto/Song_Sparrow/XC1197888 - Song Sparrow - Melospiza melodia.wav'
    # Path to audio denoised with spectral gating
    # audio2_path = 'outputs/Song_Sparrow/XC1197888 - Song Sparrow - Melospiza melodia.wav'

    audio, sr = load_standard_audio(track_path)
    noisy_audio = apply_noise(audio)
    from wavelet_threshold import epanechnikov_shrink
    wavelet_shrink_audio = epanechnikov_shrink(audio)

    _, initial_spec, _ = compute_stft(audio)
    _, noisy_spec, _ = compute_stft(noisy_audio)
    _, wavelet_spec, _ = compute_stft(wavelet_shrink_audio)

    similarity, similarity_map = SSIM(initial_spec, wavelet_spec)
    similarity_plot(similarity_map, write_to_path='./added_noise')

    # audio1, sr = load_standard_audio(audio1_path)
    # audio2, _ = load_standard_audio(audio2_path)

    # _, spec1, _ = compute_stft(audio1)
    # _, spec2, _ = compute_stft(audio2)

    # similarity, similarity_map = SSIM(spec1, spec2)

    # similarity_plot(similarity_map, write_to_path='./clean')
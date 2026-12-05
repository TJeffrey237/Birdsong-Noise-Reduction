from pathlib import Path

import librosa
import numpy as np
from glob import glob

from audio_io import compute_stft
from audio_io import load_standard_audio
from cae_denoise import denoise_waveform

from spectral_gate import spectral_gate
from wavelet_threshold import epanechnikov_shrink

from eval_metrics import SSIM
from eval_metrics import apply_gaussian_noise

from plot import compare_spectrograms
from plot import compare_similarity

def mix_birdclef_noise(
    clean_audio: np.ndarray,
    soundscape_dir: str = "data/raw/birdclef_soundscapes",
    target_snr_db: float = 0.0,
    target_sr: int = 32000,
) -> np.ndarray:
    """
    Extract an ambient noise segment from BirdCLEF soundscapes and mix it with clean_audio
    at the specified SNR (in dB).
    """
    noise_slice = None
    needed_len = len(clean_audio)

    # scan any soundscape file in soundscape_dir for its quietest segment
    files = (
        glob(f"{soundscape_dir}/*.ogg")
        + glob(f"{soundscape_dir}/*.wav")
        + glob(f"{soundscape_dir}/*.mp3")
    )
    if not files:
        raise FileNotFoundError(f"No BirdCLEF soundscape files found in {soundscape_dir}.")

    for f in files:
        y_bg, _ = load_standard_audio(f, target_sr=target_sr)
        if len(y_bg) >= needed_len:
            step = target_sr
            starts = range(0, len(y_bg) - needed_len + 1, step)
            best_start = min(starts, key=lambda s: np.mean(y_bg[s:s + needed_len] ** 2))
            noise_slice = y_bg[best_start:best_start + needed_len]
            break

    # 3. Scale noise power to achieve exact target_snr_db relative to active vocal frames
    vocal_mask = get_vocal_frame_mask(clean_audio, n_frames=len(clean_audio) // 512)
    sample_mask = np.repeat(vocal_mask, 512)[:needed_len]
    if len(sample_mask) < needed_len:
        sample_mask = np.pad(sample_mask, (0, needed_len - len(sample_mask)))

    sig_power = np.mean(clean_audio[sample_mask.astype(bool)] ** 2) + 1e-10
    noise_power = np.mean(noise_slice ** 2) + 1e-10

    target_noise_power = sig_power / (10.0 ** (target_snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)

    mixed = clean_audio + scale * noise_slice
    return np.clip(mixed, -1.0, 1.0)

def to_fixed_db_spec(raw_mag: np.ndarray, ref_max: float, top_db: float = 80.0) -> np.ndarray:
    """
    Convert linear magnitude to a normalized [0, 1] dB spectrogram using a
    shared reference peak so contrast is locked across all methods.
    """
    db = librosa.amplitude_to_db(raw_mag, ref=ref_max, top_db=top_db)
    return np.clip((db + top_db) / top_db, 0.0, 1.0)

def get_vocal_frame_mask(audio: np.ndarray, n_frames: int, frame_length: int = 2048, hop_length: int = 512, percentile: float = 75.0) -> np.ndarray:
    """
    Identify active vocalization time frames (top 25% RMS energy of the clean reference)
    to evaluate harmonic SSIM without penalizing background noise removal.
    """
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    if len(rms) > n_frames:
        rms = rms[:n_frames]
    elif len(rms) < n_frames:
        rms = np.pad(rms, (0, n_frames - len(rms)))

    threshold = np.percentile(rms, percentile)
    return rms >= threshold

def compute_inter_syllable_db_drop(y_raw: np.ndarray, y_denoised: np.ndarray, gap_mask: np.ndarray) -> float:
    """Measure background noise attenuation (dB drop) in non-vocal intervals."""
    min_len = min(len(y_raw), len(y_denoised), len(gap_mask))
    raw_power = np.mean(y_raw[:min_len][gap_mask[:min_len]] ** 2) + 1e-10
    clean_power = np.mean(y_denoised[:min_len][gap_mask[:min_len]] ** 2) + 1e-10
    return float(10.0 * np.log10(raw_power / clean_power))

def denoise_with_cae(
    noisy_audio: np.ndarray,
    checkpoint_path: str = "checkpoints/noise_model.pt",
    patch_size: int = 128,
    gain: float = 20.0,
    bias: float = 0.24,
    hop_length: int = 512,
) -> np.ndarray:
    """
    Preserve the benchmarking API while using the shared CAE denoising core.
    """
    return denoise_waveform(
        noisy_audio,
        checkpoint_path=checkpoint_path,
        patch_size=patch_size,
        gain=gain,
        bias=bias,
        hop_length=hop_length,
    ).audio

def main(
    input_path: str = (
        "data/raw/xeno_canto/Song_Sparrow/"
        "XC1197888 - Song Sparrow - Melospiza melodia.wav"
    ),
):
    if not Path(input_path).is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    checkpoint_path = "checkpoints/noise_model.pt"

    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError("CAE checkpoint does not exist.")

    # Load initial audio track
    audio, sr = load_standard_audio(input_path)
    # Apply additive noise to compare denoising techniques against initial
    # noisy_audio = np.clip(apply_gaussian_noise(audio), -1.0, 1.0)
    noisy_audio = mix_birdclef_noise(
        clean_audio=audio,
        soundscape_dir="data/raw/birdclef_soundscapes",
        target_snr_db=0.0,
        target_sr=sr,
    )

    # Apply baseline denoising techniques to get back the denoised audio tracks
    spectral_gate_denoised_audio = spectral_gate(noisy_audio, sr)
    wavelet_shrinkage_denoised_audio = epanechnikov_shrink(noisy_audio)
    cae_denoised_audio = denoise_with_cae(noisy_audio, checkpoint_path="checkpoints/noise_model.pt")

    # Get 2D time/frequency spectrograms using STFT
    raw_clean_mag, _, _ = compute_stft(audio)
    raw_noisy_mag, _, _ = compute_stft(noisy_audio)
    raw_sg_mag, _, _    = compute_stft(spectral_gate_denoised_audio)
    raw_wav_mag, _, _   = compute_stft(wavelet_shrinkage_denoised_audio)
    raw_cae_mag, _, _   = compute_stft(cae_denoised_audio)

    shared_ref = float(np.max(raw_clean_mag))
    raw_spec   = to_fixed_db_spec(raw_clean_mag, ref_max=shared_ref)
    noisy_spec = to_fixed_db_spec(raw_noisy_mag, shared_ref)
    sg_spec    = to_fixed_db_spec(raw_sg_mag, shared_ref)
    wav_spec   = to_fixed_db_spec(raw_wav_mag, shared_ref)
    cae_spec   = to_fixed_db_spec(raw_cae_mag, shared_ref)

    # Compute similarity
    basis_sim, basis_map = SSIM(raw_spec, noisy_spec)
    sg_sim, sg_map       = SSIM(raw_spec, sg_spec)
    wav_sim, wav_map     = SSIM(raw_spec, wav_spec)
    cae_sim, cae_map     = SSIM(raw_spec, cae_spec)

    # Compute Vocal-Active SSIM (Harmonic Preservation) & Inter-Syllable dB Drop
    vocal_frames = get_vocal_frame_mask(audio, n_frames=raw_spec.shape[1])
    sample_vocal_mask = np.repeat(vocal_frames, 512)[:len(audio)]
    if len(sample_vocal_mask) < len(audio):
        sample_vocal_mask = np.pad(sample_vocal_mask, (0, len(audio) - len(sample_vocal_mask)))
    gap_mask = ~sample_vocal_mask.astype(bool)

    print("\n--- Benchmark Results ---")
    methods = [
        ("Noisy Input", noisy_audio, noisy_spec, basis_sim),
        ("Spectral Gate", spectral_gate_denoised_audio, sg_spec, sg_sim),
        ("Wavelet Shrinkage", wavelet_shrinkage_denoised_audio, wav_spec, wav_sim),
        ("CAE Soft Masking", cae_denoised_audio, cae_spec, cae_sim),
    ]

    for name, y_est, spec_est, full_ssim in methods:
        vocal_ssim, _ = SSIM(raw_spec[:, vocal_frames], spec_est[:, vocal_frames])
        db_drop       = compute_inter_syllable_db_drop(noisy_audio, y_est, gap_mask)
        print(
            f"{name:<20} | Full SSIM: {full_ssim:.4f} | "
            f"Vocal-Active SSIM: {vocal_ssim:.4f} | "
            f"Inter-Syllable dB Drop: {db_drop:+.2f} dB"
        )

    # Compare spectrograms to a shared plot
    compare_spectrograms(
        spectrograms=[
            raw_spec,
            noisy_spec,
            sg_spec,
            wav_spec,
            cae_spec
        ],
        titles=[
            "Original",
            "Noisy",
            "Spectral Gate",
            "Wavelet Shrinkage",
            "Convolutional Autoencoder"
        ]
    )

    # Compare similarity maps to a shared plot
    compare_similarity(
        similarity_maps=[
            basis_map,
            sg_map,
            wav_map,
            cae_map
        ],
        similarities=[
            basis_sim,
            sg_sim,
            wav_sim,
            cae_sim
        ],
        titles=[
            "Noisy",
            "Spectral Gate",
            "Wavelet Shrinkage",
            "Convolutional Autoencoder"
        ]
    )

    print("End of program.")

if __name__ == "__main__":
    main()
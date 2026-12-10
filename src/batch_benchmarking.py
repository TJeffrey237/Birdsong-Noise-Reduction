from glob import glob
from pathlib import Path
import csv
import numpy as np
import torch
import librosa

from audio_io import compute_stft, load_standard_audio, synthesize_istft
from spectral_gate import spectral_gate
from wavelet_threshold import epanechnikov_shrink
from model_cae import SpectrogramCAE
from eval_metrics import SSIM


def to_fixed_db_spec(raw_mag: np.ndarray, ref_max: float, top_db: float = 80.0) -> np.ndarray:
    db = librosa.amplitude_to_db(raw_mag, ref=ref_max, top_db=top_db)
    return np.clip((db + top_db) / top_db, 0.0, 1.0)


def get_vocal_frame_mask(
    audio: np.ndarray,
    n_frames: int,
    frame_length: int = 2048,
    hop_length: int = 512,
    percentile: float = 75.0,
) -> np.ndarray:
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    if len(rms) > n_frames:
        rms = rms[:n_frames]
    elif len(rms) < n_frames:
        rms = np.pad(rms, (0, n_frames - len(rms)))
    threshold = np.percentile(rms, percentile)
    return rms >= threshold


def compute_inter_syllable_db_drop(y_raw: np.ndarray, y_denoised: np.ndarray, gap_mask: np.ndarray) -> float:
    min_len = min(len(y_raw), len(y_denoised), len(gap_mask))
    if not np.any(gap_mask[:min_len]):
        return 0.0
    raw_power = np.mean(y_raw[:min_len][gap_mask[:min_len]] ** 2) + 1e-10
    clean_power = np.mean(y_denoised[:min_len][gap_mask[:min_len]] ** 2) + 1e-10
    return float(10.0 * np.log10(raw_power / clean_power))


def load_birdclef_soundscapes(
    soundscape_dir: str = "data/raw/birdclef_soundscapes",
    target_sr: int = 32000,
) -> list[tuple[str, np.ndarray]]:
    """
    Pre-load all BirdCLEF ambient soundscapes from soundscape_dir once so batch
    mixing doesn't re-decode audio files 61 times.
    """
    loaded_tracks = []
    seen_paths = set()

    for ext in ("*.ogg", "*.wav", "*.mp3", "*.flac"):
        for f in sorted(glob(str(Path(soundscape_dir) / ext))):
            if f not in seen_paths:
                y_bg, _ = load_standard_audio(f, target_sr=target_sr)
                loaded_tracks.append((Path(f).name, y_bg))
                seen_paths.add(f)

    if not loaded_tracks:
        raise FileNotFoundError(f"No BirdCLEF soundscape files found in {soundscape_dir}.")

    return loaded_tracks


def mix_birdclef_noise(
    clean_audio: np.ndarray,
    soundscapes: list[tuple[str, np.ndarray]],
    file_index: int = 0,
    target_snr_db: float = 0.0,
    target_sr: int = 32000,
) -> np.ndarray:
    """
    Rotate across pre-loaded BirdCLEF soundscapes (using file_index so each clip
    gets varied real-world habitat noise), pick the quietest contiguous slice
    via RMS power, and mix at exact target_snr_db relative to vocal frames.
    """
    needed_len = len(clean_audio)
    noise_slice = None
    n_scapes = len(soundscapes)

    for offset in range(n_scapes):
        _, y_bg = soundscapes[(file_index + offset) % n_scapes]
        if len(y_bg) >= needed_len:
            step = target_sr
            starts = range(0, len(y_bg) - needed_len + 1, step)
            best_start = min(starts, key=lambda s: np.mean(y_bg[s : s + needed_len] ** 2))
            noise_slice = y_bg[best_start : best_start + needed_len]
            break

    if noise_slice is None:
        raise ValueError("No BirdCLEF soundscape file long enough to match clean_audio.")

    vocal_mask = get_vocal_frame_mask(clean_audio, n_frames=max(1, needed_len // 512))
    sample_mask = np.repeat(vocal_mask, 512)[:needed_len]
    if len(sample_mask) < needed_len:
        sample_mask = np.pad(sample_mask, (0, needed_len - len(sample_mask)))

    sig_power = np.mean(clean_audio[sample_mask.astype(bool)] ** 2) + 1e-10
    noise_power = np.mean(noise_slice ** 2) + 1e-10

    target_noise_power = sig_power / (10.0 ** (target_snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)

    mixed = clean_audio + scale * noise_slice
    return np.clip(mixed, -1.0, 1.0)


def denoise_with_cae(
    noisy_audio: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    patch_size: int = 128,
    gain: float = 20.0,
    bias: float = 0.24,
    hop_length: int = 512,
) -> np.ndarray:
    raw_noisy_mag, noisy_spec, noisy_phase = compute_stft(noisy_audio, hop_length=hop_length)
    num_bins, num_frames = noisy_spec.shape

    if num_bins < patch_size or num_frames < patch_size:
        raise ValueError(f"Spectrogram too small for {patch_size}x{patch_size} patches: {noisy_spec.shape}")

    reconstructed_noise = np.zeros_like(noisy_spec, dtype=np.float32)
    overlap_counts = np.zeros_like(noisy_spec, dtype=np.float32)
    step = patch_size // 2

    def window_starts(length):
        return sorted(set(range(0, length - patch_size + 1, step)) | {length - patch_size})

    with torch.no_grad():
        for f in window_starts(num_bins):
            for t in window_starts(num_frames):
                patch = noisy_spec[f : f + patch_size, t : t + patch_size]
                patch_tensor = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).float().to(device)
                reconstructed_patch = model(patch_tensor).squeeze().cpu().numpy()

                reconstructed_noise[f : f + patch_size, t : t + patch_size] += reconstructed_patch
                overlap_counts[f : f + patch_size, t : t + patch_size] += 1.0

    covered = overlap_counts > 0
    reconstructed_noise[covered] /= overlap_counts[covered]
    reconstructed_noise[~covered] = np.median(noisy_spec)

    residual = np.maximum(0.0, noisy_spec - reconstructed_noise)
    soft_mask = np.clip(1.0 / (1.0 + np.exp(-gain * (residual - bias))), 0.0, 1.0)

    clean_linear_mag = raw_noisy_mag * soft_mask
    denoised_audio = synthesize_istft(clean_linear_mag, noisy_phase, hop_length=hop_length)
    return denoised_audio[: len(noisy_audio)]


def run_batch_benchmark(
    data_dir: str = "data/raw/xeno_canto",
    soundscape_dir: str = "data/raw/birdclef_soundscapes",
    checkpoint_path: str = "checkpoints/noise_model.pt",
    output_csv: str = "outputs/xeno_canto_birdclef_benchmark_results.csv",
    target_snr_db: float = 0.0,
    save_denoised_wavs: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpectrogramCAE().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    print("Pre-loading BirdCLEF ambient soundscapes...")
    soundscapes = load_birdclef_soundscapes(
        soundscape_dir=soundscape_dir,
        target_sr=32000,
    )
    print(f"Loaded {len(soundscapes)} soundscape files.\n")

    audio_extensions = {".wav", ".mp3", ".ogg", ".flac"}
    audio_files = sorted(
        [p for p in Path(data_dir).rglob("*") if p.suffix.lower() in audio_extensions]
    )

    if not audio_files:
        raise FileNotFoundError(f"No audio files found under {data_dir}")

    print(f"Found {len(audio_files)} recordings across {data_dir}. Running on {device} (SNR={target_snr_db} dB)...\n")

    method_names = ["Noisy Input", "Spectral Gate", "Wavelet Shrinkage", "CAE Soft Masking"]
    metrics_store = {
        m: {"full_ssim": [], "vocal_ssim": [], "db_drop": []} for m in method_names
    }
    per_file_rows = []

    if save_denoised_wavs:
        Path("outputs/denoised_library_birdclef").mkdir(parents=True, exist_ok=True)

    for idx, file_path in enumerate(audio_files, start=1):
        species = file_path.parent.name
        try:
            audio, sr = load_standard_audio(str(file_path))
            if len(audio) < 128 * 512:
                print(f"[{idx}/{len(audio_files)}] Skipping short clip: {file_path.name}")
                continue

            noisy_audio = mix_birdclef_noise(
                clean_audio=audio,
                soundscapes=soundscapes,
                file_index=idx - 1,
                target_snr_db=target_snr_db,
                target_sr=sr,
            )

            sg_audio = spectral_gate(noisy_audio, sr)
            wav_audio = epanechnikov_shrink(noisy_audio)
            cae_audio = denoise_with_cae(noisy_audio, model=model, device=device)

            if save_denoised_wavs:
                import soundfile as sf
                out_dir = Path("outputs/denoised_library_birdclef") / species
                out_dir.mkdir(parents=True, exist_ok=True)
                sf.write(out_dir / f"{file_path.stem}_cae.wav", cae_audio, sr)

            raw_clean_mag, _, _ = compute_stft(audio)
            shared_ref = float(np.max(raw_clean_mag)) + 1e-10
            raw_spec = to_fixed_db_spec(raw_clean_mag, shared_ref)

            vocal_frames = get_vocal_frame_mask(audio, n_frames=raw_spec.shape[1])
            sample_vocal_mask = np.repeat(vocal_frames, 512)[: len(audio)]
            if len(sample_vocal_mask) < len(audio):
                sample_vocal_mask = np.pad(sample_vocal_mask, (0, len(audio) - len(sample_vocal_mask)))
            gap_mask = ~sample_vocal_mask.astype(bool)

            candidates = [
                ("Noisy Input", noisy_audio),
                ("Spectral Gate", sg_audio),
                ("Wavelet Shrinkage", wav_audio),
                ("CAE Soft Masking", cae_audio),
            ]

            for name, y_est in candidates:
                mag_est, _, _ = compute_stft(y_est)
                spec_est = to_fixed_db_spec(mag_est, shared_ref)

                full_ssim, _ = SSIM(raw_spec, spec_est)
                vocal_ssim, _ = SSIM(raw_spec[:, vocal_frames], spec_est[:, vocal_frames])
                db_drop = compute_inter_syllable_db_drop(noisy_audio, y_est, gap_mask)

                metrics_store[name]["full_ssim"].append(full_ssim)
                metrics_store[name]["vocal_ssim"].append(vocal_ssim)
                metrics_store[name]["db_drop"].append(db_drop)

                per_file_rows.append({
                    "species": species,
                    "filename": file_path.name,
                    "method": name,
                    "full_ssim": round(full_ssim, 4),
                    "vocal_ssim": round(vocal_ssim, 4),
                    "db_drop": round(db_drop, 2),
                })

            if idx % 10 == 0 or idx == len(audio_files):
                print(f"Processed {idx}/{len(audio_files)} recordings...")

        except Exception as e:
            print(f"[{idx}/{len(audio_files)}] Error processing {file_path.name}: {e}")

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["species", "filename", "method", "full_ssim", "vocal_ssim", "db_drop"]
        )
        writer.writeheader()
        writer.writerows(per_file_rows)

    n_evaluated = len(metrics_store["CAE Soft Masking"]["full_ssim"])
    print(f"\n=== Final Xeno-Canto + BirdCLEF Noise Benchmark (N = {n_evaluated} Recordings, SNR = {target_snr_db} dB) ===")
    print(f"{'Method':<20} | {'Full SSIM':<17} | {'Vocal-Active SSIM':<19} | {'Inter-Syllable dB Drop'}")
    print("-" * 82)

    for name in method_names:
        f_mean, f_std = np.mean(metrics_store[name]["full_ssim"]), np.std(metrics_store[name]["full_ssim"])
        v_mean, v_std = np.mean(metrics_store[name]["vocal_ssim"]), np.std(metrics_store[name]["vocal_ssim"])
        d_mean, d_std = np.mean(metrics_store[name]["db_drop"]), np.std(metrics_store[name]["db_drop"])

        print(
            f"{name:<20} | "
            f"{f_mean:.4f} ± {f_std:.4f} | "
            f"{v_mean:.4f} ± {v_std:.4f}   | "
            f"{d_mean:+.2f} ± {d_std:.2f} dB"
        )

    print(f"\nDetailed per-recording CSV saved to: {output_csv}")


if __name__ == "__main__":
    run_batch_benchmark()
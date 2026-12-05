# Unsupervised Bioacoustic Denoising via 2D Convolutional Autoencoder

An unsupervised audio enhancement pipeline that isolates wild avian vocalizations from non-stationary environmental noise (wind, rain, mechanical rumble) without requiring paired clean ground-truth audio.

## Overview
1. **Time-Frequency Decomposition:** Resamples field audio to 32 kHz mono and extracts normalized STFT magnitude spectrograms while caching original phase angles.
2. **Ambient Manifold Modeling:** Trains a 2D Convolutional Autoencoder (CAE) exclusively on unannotated background noise patches (`128 × 128`).
3. **Residual Soft Masking:** Uses reconstruction errors ($R = \max(0, |S_{\text{noisy}}| - \hat{S}_{\text{noise}})$) where bird syllables fail reconstruction to derive a continuous Sigmoid gain mask ($M \in [0, 1]$).
4. **Waveform Synthesis:** Multiplies the original magnitude spectrogram by $M$ and recombines it with the untouched phase via Inverse STFT (ISTFT) to export clean `.wav` audio.

## Repository Structure
```text
Root/
├── data/
│   ├── raw/
│   │   ├── birdclef_soundscapes/   # Continuous PAM .ogg files for noise patch extraction
│   │   ├── xeno_canto/             # Focal species .mp3 test recordings (4 species subfolders)
│   └── └── train_soundscape_labels.csv
├── src/
│   ├── audio_io.py                 # 32 kHz resampling, STFT/ISTFT transforms, phase caching
│   ├── dataset.py                  # PyTorch Dataset loader for ambient noise patches
│   ├── model_cae.py                # 2D Convolutional Autoencoder architecture
│   ├── train.py                    # Self-supervised MSE training loop
│   ├── spectral_gate.py            # Spectral gating
|   ├── wavelet_thresholding.py     # Wavelets
│   ├── cae_denoise.py              # The denoising algorithm
│   ├── denoise_pipeline.py         # Main handler within the CLI
│   └── benchmarking.py             # SSIM, dB noise attenuation
├── checkpoints/                    # Saved model weights (noise_model.pt)
├── outputs/                        # Denoised .wav files and comparison plots
```

## Setup & Installation
1. Install PyTorch (with CUDA support if using an NVIDIA GPU) from [pytorch.org](https://pytorch.org/).

## Usage
Use `src/denoise_pipeline.py` as the unified entry point for training, inference, and benchmarking:
RUN ``python src\denoise_pipeline.py`` IN YOUR TERMINAL

## Authors
* **Tyler Jeffrey**
* **Bryce Panza**
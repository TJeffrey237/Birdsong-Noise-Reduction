# Unsupervised Bioacoustic Denoising via 2D Convolutional Autoencoder

An unsupervised audio enhancement pipeline that isolates wild avian vocalizations from non-stationary environmental noise (wind, rain, mechanical rumble) without requiring paired clean ground-truth audio.

**Project Website:** [Birdsong Noise Reduction](https://tjeffrey237.github.io/BirdsongNoiseReductionWebsite/)

## Authors
* **Tyler Jeffrey**: Signal Processing, 2D CAE, Soft Masking
* **Bryce Panza**: DSP & Wavelet Baselines & Acoustic Evaluation, Plotting

## Overview
1. **Time-Frequency Decomposition:** Resamples field audio to 32 kHz mono and extracts normalized STFT magnitude spectrograms ($N_{\text{FFT}}=2048$, hop $=512$) while caching original phase angles.
2. **Noise Manifold Training:** Trains a 2D Convolutional Autoencoder (CAE) exclusively on unannotated background noise patches (`128 × 128`).
3. **Residual Soft Masking:** Uses reconstruction errors, where structured bird syllables fail reconstruction—to derive a continuous Sigmoid gain mask ($M \in [0, 1]$).
4. **Waveform Synthesis:** Multiplies the original magnitude spectrogram by the soft mask and recombines it with the untouched phase via Inverse STFT (ISTFT) to export clean `.wav` audio.

## Repository Structure
```text
Root/
├── data/
│   ├── processed/
│   └── raw/
│       ├── birdclef_soundscapes/   # Continuous PAM .ogg files for noise patch extraction
│       └── xeno_canto/
│           ├── American_Robin/
│           ├── Black-capped_Chickadee/
│           ├── Great_Horned_Owl/
│           └── Song_Sparrow/
├── src/
│   ├── __init__.py
│   ├── audio_io.py                 # 32 kHz resampling, STFT/ISTFT transforms, phase caching
│   ├── batch_benchmarking.py       # Batch evaluation across Xeno-Canto test recordings
│   ├── benchmarking.py             # SSIM harmonic retention & inter-syllable dB attenuation
│   ├── cae_denoise.py              # Sliding-window CAE residual & soft-mask denoising
│   ├── dataset.py                  # PyTorch Dataset loader for ambient noise patches
│   ├── denoise_pipeline.py         # Unified CLI entry point (train, denoise, benchmark)
│   ├── eval_metrics.py             # Spectrogram similarity and noise metric helpers
│   ├── model_cae.py                # 2D Convolutional Autoencoder architecture
│   ├── plot.py                     # Comparison plotting utilities
│   ├── spectral_gate.py            # Non-stationary spectral gating baseline
│   ├── train.py                    # Self-supervised MSE training loop
│   ├── wavelet_threshold.py        # Multiresolution wavelet shrinkage baseline
│   └── spectrogram/
│       ├── __init__.py
│       ├── compare_spectrograms.py
│       └── show_spectrogram.py
├── checkpoints/
│   └── noise_model.pt              # Saved model weights
└── outputs/
    └── denoised_library_birdclef/  # Outputted library of denoised audio recordings
```

## Required Libraries & Dependencies

Use **Python 3.10 or newer** with a PyTorch build that supports your Python version. The code imports these libraries:

* **Deep Learning & Tensor Operations:** `torch`, `numpy`, `pandas`
* **Audio Processing & Spectral Transforms:** `librosa`, `soundfile`
* **Classical Denoising Baselines:** `noisereduce`, `PyWavelets`
* **Evaluation & Visualization:** `scikit-image`, `matplotlib`, `tqdm`

## Setup & Installation

1. **Install PyTorch:** Install `torch` with the appropriate CPU or CUDA build from [pytorch.org](https://pytorch.org/).
2. **Install Remaining Dependencies:** Run the following command to install the remaining project dependencies:
   ```bash
   pip install numpy pandas librosa soundfile noisereduce PyWavelets scikit-image matplotlib tqdm
   ```
3. **Training Soundscapes:** Download soundscapes from [BirdCLEF](https://www.kaggle.com/c/birdclef-2021/) and place the `.ogg` audio files inside `data/raw/birdclef_soundscapes/`.
<<<<<<< HEAD
4. **Evaluation Recordings:** Download focal avian vocalizations from [Xeno-Canto](https://xeno-canto.org/) and organize them into species subfolders inside `data/raw/xeno_canto/`. For this project, we used 61 recordings (16 Song Sparrow, 15 Great Horned Owl, 15 American Robin, and 15 Black Capped Chickadee). 
>>>>>>> Stashed changes
=======
4. **Evaluation Recordings:** Download focal avian vocalizations from [Xeno-Canto](https://xeno-canto.org/) and organize them into species subfolders inside `data/raw/xeno_canto/`.
>>>>>>> 9c005b5a305ef0375620b758e448043ce4acb3c3

## Usage

Use `src/denoise_pipeline.py` from the repository root as the unified CLI entry point for training, inference, and benchmarking:

```bash
python src/denoise_pipeline.py
```

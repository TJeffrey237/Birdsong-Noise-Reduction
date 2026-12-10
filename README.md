# Unsupervised Bioacoustic Denoising via 2D Convolutional Autoencoder

An unsupervised audio enhancement pipeline that isolates wild avian vocalizations from non-stationary environmental noise (wind, rain, mechanical rumble) without requiring paired clean ground-truth audio.\
\
Project Website: [Web Link](https://tjeffrey237.github.io/BirdsongNoiseReductionWebsite/)

## Overview
1. **Time-Frequency Decomposition:** Resamples field audio to 32 kHz mono and extracts normalized STFT magnitude spectrograms while caching original phase angles.
2. **Training:** Trains a 2D Convolutional Autoencoder (CAE) exclusively on unannotated background noise patches (`128 × 128`).
3. **Residual Soft Masking:** Uses reconstruction errors where bird syllables fail reconstruction to derive a continuous Sigmoid gain mask.
4. **Waveform Synthesis:** Multiplies the original magnitude spectrogram and recombines it with the untouched phase via Inverse STFT (ISTFT) to export clean `.wav` audio.

## Repository Structure
```text
Root/
├── data/
│   ├── raw/
│   │   ├── birdclef_soundscapes/   # Continuous PAM .ogg files for noise patch extraction
│   │   ├── xeno_canto/             # Focal species .mp3 test recordings (4 species subfolders)
│   └── └── train_soundscape_labels.csv # available file for noise patch extraction (not currently used)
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
<<<<<<< Updated upstream
1. Install PyTorch (with CUDA support if using an NVIDIA GPU) from [pytorch.org](https://pytorch.org/).
2. For training, use the birdCLEF soundscapes [birdCLEF](https://www.kaggle.com/c/birdclef-2021/), place it inside the `birdclef_soundscapes` folder.
3. Download sample vocalizations to use from the xeno-canto [Xeno-Canto](https://xeno-canto.org/) archive.
=======

1. **Install PyTorch:** Install `torch` with the appropriate CPU or CUDA build from [pytorch.org](https://pytorch.org/).
2. **Install Remaining Dependencies:** Run the following command to install the remaining project dependencies:
   ```bash
   pip install numpy pandas librosa soundfile noisereduce PyWavelets scikit-image matplotlib tqdm
   ```
3. **Training Soundscapes:** Download soundscapes from [BirdCLEF](https://www.kaggle.com/c/birdclef-2021/) and place the `.ogg` audio files inside `data/raw/birdclef_soundscapes/`.
4. **Evaluation Recordings:** Download focal avian vocalizations from [Xeno-Canto](https://xeno-canto.org/) and organize them into species subfolders inside `data/raw/xeno_canto/`. For this project, we used 61 recordings (16 Song Sparrow, 15 Great Horned Owl, 15 American Robin, and 15 Black Capped Chickadee). 
>>>>>>> Stashed changes

## Usage
Use `src/denoise_pipeline.py` as the unified entry point for training, inference, and benchmarking:
RUN ``python src\denoise_pipeline.py`` IN YOUR TERMINAL

## Authors
* **Tyler Jeffrey**
* **Bryce Panza**

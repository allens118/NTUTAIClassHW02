# NTUT AI Class HW02
## Assignment 2: Autoencoders on MNIST (CAE / VAE / DAE)

This repository contains a complete PyTorch implementation for **AI 2024 - Assignment 2**.
It includes model training, quantitative evaluation (MSE), visualization outputs, and report generation scripts.

## Features

- Three model implementations:
  - `CAE` (Convolutional Autoencoder)
  - `VAE` (Variational Autoencoder)
  - `DAE` (Denoising Autoencoder)
- Training + evaluation pipeline on MNIST
- Output artifacts:
  - loss curves
  - reconstruction comparisons
  - VAE latent-space visualization
  - VAE generated samples
  - metrics JSON files
- Automated report generation:
  - `report_final.md`
  - report pages as PNG images
- MQTT publishing for generated images

## Project Structure

```text
hw02/
?? src/
?  ?? train_ae.py
?  ?? generate_report.py
?  ?? render_report_images.py
?  ?? publish_mqtt_images.py
?? AI2024_Assignment2_AE.md
?? report_template.md
?? requirements.txt
?? README.md
```

## Environment Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Training

### Full training (recommended)

```powershell
python src/train_ae.py --models cae vae dae --epochs 10 --batch-size 128 --lr 0.001 --num-workers 0
```

### Quick smoke test

```powershell
python src/train_ae.py --models cae vae dae --epochs 1 --batch-size 64 --num-workers 0
```

## Generate Report Files

```powershell
python src/generate_report.py
python src/render_report_images.py --input report_final.md --output-dir outputs/report_images
```

Generated files:
- `report_final.md`
- `outputs/report_images/report_page_01.png`, `report_page_02.png`

## Publish Images to MQTT

```powershell
python src/publish_mqtt_images.py --host jetsion.com --topic-prefix ntut/HW2 --retain
```

This publishes all PNG files under `outputs/` to topics:
- `ntut/HW2/image_01`
- `ntut/HW2/image_02`
- ...

## Security & Privacy

Sensitive content is excluded from version control through `.gitignore`, including:
- virtual environments
- generated artifacts
- local datasets
- `.env` files and private key files

## Notes

- Training time depends on device (CPU/GPU) and run session.
- For reproducibility, use a fixed random seed (`--seed` in `train_ae.py`).

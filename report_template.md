# AI 2024 Assignment 2 Report
## Autoencoders on MNIST (CAE / VAE / DAE)

- Course: AI 2024
- Assignment: HW2 - Autoencoders (AE)
- Student Name: <!-- your name -->
- Student ID: <!-- your id -->
- Date: <!-- yyyy-mm-dd -->
- Framework: <!-- PyTorch / TensorFlow -->

## Abstract

This report implements and evaluates three autoencoder variants on the MNIST dataset: Convolutional Autoencoder (CAE), Variational Autoencoder (VAE), and Denoising Autoencoder (DAE). We compare reconstruction quality using Mean Squared Error (MSE), analyze training behavior, and visualize latent representations and generated samples.

## 1. Introduction

Autoencoders learn compact latent representations by reconstructing inputs. In this assignment:
- **CAE** focuses on reconstruction quality for image data.
- **VAE** learns a probabilistic latent space for generation.
- **DAE** learns robust features by reconstructing clean images from noisy inputs.

## 2. Dataset

- Dataset: MNIST
- Source: https://yann.lecun.com/exdb/mnist/
- Size: 70,000 grayscale images (28x28), classes 0-9
- Split: <!-- e.g., 60,000 train / 10,000 test -->
- Preprocessing: <!-- normalization / tensor conversion -->

## 3. Methodology

### 3.1 Convolutional Autoencoder (CAE)

- Encoder design: <!-- conv blocks / latent dim -->
- Decoder design: <!-- transpose conv blocks -->
- Loss: <!-- e.g., MSE -->
- Design rationale: <!-- why this architecture -->

### 3.2 Variational Autoencoder (VAE)

- Encoder outputs: mean and log-variance
- Reparameterization: z = mu + sigma * epsilon
- Loss: reconstruction loss + KL divergence
- Latent dimension: <!-- fill -->
- Design rationale: <!-- why this architecture -->

### 3.3 Denoising Autoencoder (DAE)

- Noise type: <!-- Gaussian / salt-pepper -->
- Noise level: <!-- fill -->
- Training target: clean image
- Loss: <!-- e.g., MSE -->
- Design rationale: <!-- why this setup -->

## 4. Experimental Setup

- Optimizer: <!-- Adam / SGD -->
- Learning rate: <!-- fill -->
- Batch size: <!-- fill -->
- Epochs: <!-- fill -->
- Device: <!-- CPU / GPU -->
- Random seed: <!-- fill -->

## 5. Results

### 5.1 Quantitative Comparison (MSE)

| Model | Train MSE | Validation/Test MSE | Notes |
|---|---:|---:|---|
| CAE | <!-- fill --> | <!-- fill --> | <!-- fill --> |
| VAE | <!-- fill --> | <!-- fill --> | <!-- fill --> |
| DAE | <!-- fill --> | <!-- fill --> | <!-- fill --> |

### 5.2 Training Curves

- Figure 1: CAE training loss
- Figure 2: VAE training loss
- Figure 3: DAE training loss

Insert figures here:

![CAE Loss](outputs/figures/cae_loss.png)
![VAE Loss](outputs/figures/vae_loss.png)
![DAE Loss](outputs/figures/dae_loss.png)

### 5.3 Reconstruction Quality

Original vs reconstructed examples for each model:

![CAE Reconstruction](outputs/figures/cae_reconstruction.png)
![VAE Reconstruction](outputs/figures/vae_reconstruction.png)
![DAE Reconstruction](outputs/figures/dae_reconstruction.png)

### 5.4 VAE Latent Space and Generated Samples

![VAE Latent Space](outputs/figures/vae_latent_space.png)
![VAE Generated Samples](outputs/figures/vae_generated_samples.png)

## 6. Discussion

### 6.1 Model Performance

- Which model has the lowest test MSE? <!-- fill -->
- Trade-off between reconstruction sharpness and generative capability: <!-- fill -->

### 6.2 CAE vs VAE vs DAE

- CAE strengths/weaknesses: <!-- fill -->
- VAE strengths/weaknesses: <!-- fill -->
- DAE strengths/weaknesses: <!-- fill -->

### 6.3 Failure Cases and Error Analysis

- Typical failure patterns: <!-- fill -->
- Possible causes: <!-- fill -->
- Improvement ideas: <!-- fill -->

## 7. Conclusion

Summarize key findings:
1. Reconstruction comparison using MSE.
2. Effectiveness of denoising in DAE.
3. Latent-space interpretability and sample generation in VAE.

## References

1. MNIST Dataset: https://yann.lecun.com/exdb/mnist/
2. Auto-Encoding Variational Bayes, Kingma & Welling (2013)
3. Denoising Autoencoders, Vincent et al. (2008)

## Appendix (Optional)

- Hyperparameter grid
- Additional generated samples
- Runtime / hardware details
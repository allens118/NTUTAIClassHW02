# AI 2024 Assignment 2 Report
## Autoencoders on MNIST (CAE / VAE / DAE)

- Framework: PyTorch
- Dataset: MNIST (70,000 grayscale images, 28x28)
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 10
- Batch size: 128

## 1. Objective

This report compares Convolutional Autoencoder (CAE), Variational Autoencoder (VAE), and Denoising Autoencoder (DAE) on MNIST. Evaluation focuses on reconstruction quality (MSE), training behavior, and visualization outcomes.

## 2. Quantitative Results

| Model | Final Train Loss | Final Test MSE | Best Test MSE | Training Time (sec) |
|---|---:|---:|---:|---:|
| CAE | 0.000515 | 0.000490 | 0.000490 | 148.3 |
| VAE | 0.067317 | 0.067546 | 0.067527 | 169.8 |
| DAE | 0.112003 | 0.113958 | 0.113958 | 148.8 |

### Comparison Chart

![Model Comparison](outputs/figures/model_comparison.png)

## 3. Training Curves

![CAE Loss](outputs/figures/cae_loss.png)
![VAE Loss](outputs/figures/vae_loss.png)
![DAE Loss](outputs/figures/dae_loss.png)

## 4. Reconstruction Results

![CAE Reconstruction](outputs/figures/cae_reconstruction.png)
![VAE Reconstruction](outputs/figures/vae_reconstruction.png)
![DAE Reconstruction](outputs/figures/dae_reconstruction.png)

## 5. VAE Latent Space and Generation

![VAE Latent Space](outputs/figures/vae_latent_space.png)
![VAE Generated Samples](outputs/figures/vae_generated_samples.png)

## 6. Discussion

1. **Reconstruction quality:** CAE provides the best reconstruction performance by final test MSE.
2. **VAE behavior:** VAE supports generative sampling and interpretable latent-space visualization, but reconstruction MSE is higher than deterministic autoencoders.
3. **DAE robustness:** DAE effectively learns denoising behavior and improves reconstruction under noisy input conditions.
4. **Runtime note:** training times were collected from separate runs and may vary by runtime environment/session.

## 7. Conclusion

The three models demonstrate different strengths:
- CAE: strongest pure reconstruction quality in this experiment.
- VAE: best for generation and latent-space analysis.
- DAE: practical denoising capability with competitive reconstruction quality.

Overall, model choice should follow task goals (reconstruction vs generation vs robustness).

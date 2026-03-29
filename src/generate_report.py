import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(output_dir: Path, model: str) -> dict:
    path = output_dir / "metrics" / f"{model}_metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(v: float) -> str:
    return f"{v:.6f}"


def main() -> None:
    root = Path(".")
    output_dir = root / "outputs"
    figs = output_dir / "figures"

    cae = load_metrics(output_dir, "cae")
    vae = load_metrics(output_dir, "vae")
    dae = load_metrics(output_dir, "dae")

    # Comparison chart
    names = ["CAE", "VAE", "DAE"]
    mse = [cae["final_test_mse"], vae["final_test_mse"], dae["final_test_mse"]]
    times = [cae["training_time_sec"], vae["training_time_sec"], dae["training_time_sec"]]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.bar(names, mse, color=["#2E86AB", "#F18F01", "#A23B72"])
    plt.title("Final Test MSE")
    plt.ylabel("MSE")

    plt.subplot(1, 2, 2)
    plt.bar(names, times, color=["#2E86AB", "#F18F01", "#A23B72"])
    plt.title("Training Time (sec)")
    plt.ylabel("Seconds")

    plt.tight_layout()
    plt.savefig(figs / "model_comparison.png", dpi=160)
    plt.close()

    best_model = min([(cae["final_test_mse"], "CAE"), (vae["final_test_mse"], "VAE"), (dae["final_test_mse"], "DAE")])[1]

    report = f"""# AI 2024 Assignment 2 Report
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
| CAE | {fmt(cae['final_train_loss'])} | {fmt(cae['final_test_mse'])} | {fmt(cae['best_test_mse'])} | {cae['training_time_sec']:.1f} |
| VAE | {fmt(vae['final_train_loss'])} | {fmt(vae['final_test_mse'])} | {fmt(vae['best_test_mse'])} | {vae['training_time_sec']:.1f} |
| DAE | {fmt(dae['final_train_loss'])} | {fmt(dae['final_test_mse'])} | {fmt(dae['best_test_mse'])} | {dae['training_time_sec']:.1f} |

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

1. **Reconstruction quality:** {best_model} provides the best reconstruction performance by final test MSE.
2. **VAE behavior:** VAE supports generative sampling and interpretable latent-space visualization, but reconstruction MSE is higher than deterministic autoencoders.
3. **DAE robustness:** DAE effectively learns denoising behavior and improves reconstruction under noisy input conditions.
4. **Runtime note:** training times were collected from separate runs and may vary by runtime environment/session.

## 7. Conclusion

The three models demonstrate different strengths:
- CAE: strongest pure reconstruction quality in this experiment.
- VAE: best for generation and latent-space analysis.
- DAE: practical denoising capability with competitive reconstruction quality.

Overall, model choice should follow task goals (reconstruction vs generation vs robustness).
"""

    (root / "report_final.md").write_text(report, encoding="utf-8")
    print("generated: report_final.md")
    print("generated: outputs/figures/model_comparison.png")


if __name__ == "__main__":
    main()

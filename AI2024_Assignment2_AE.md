# AI 2024 - Assignment 2: Autoencoders (AE)

## 📌 作業說明

在本次作業中，你將探索並實作不同類型的 Autoencoder，並應用於 MNIST 資料集。重點包含三種 Autoencoder 架構：

- **Convolutional Autoencoder (CAE)**：著重於影像重建的清晰度與品質。
- **Variational Autoencoder (VAE)**：強調生成新影像與潛在空間（latent space）的視覺化。
- **Denoising Autoencoder (DAE)**：著重於從含有雜訊的輸入資料中進行去噪。

## 🧠 MNIST 資料集

- 🔗 Dataset: https://yann.lecun.com/exdb/mnist/
- MNIST 包含 70,000 張灰階手寫數字圖片（0–9）。
- 是機器學習模型常用的基準測試資料集。

## ⚙️ 任務要求

### 1. Model Construction

實作三種 Autoencoder 模型：

- CAE
- VAE
- DAE

> 可使用 TensorFlow 或 PyTorch。

### 2. Model Training

設定適當的訓練參數：

- Optimizer
- Learning rate
- Batch size

#### VAE

- 視覺化 latent space
- 展示生成的新樣本

#### DAE

- 使用加入雜訊的資料進行訓練
- 學習去噪能力

### 3. Performance Evaluation

比較模型重建效果，使用指標：

- Mean Squared Error (MSE)

### 4. Results Visualization

需呈現以下內容：

- 重建結果（Reconstruction）
- 原圖 vs 重建圖比較
- 訓練 loss 曲線
- VAE 的 latent space 視覺化
- VAE 生成樣本展示

## 📦 繳交內容（Deliverables）

### 1. 程式碼

- 完整實作
- 含適當註解

### 2. 報告（Report）

需包含：

- 重建準確度
- Loss 指標分析
- 模型設計的理由

### 3. 視覺化結果

- 訓練曲線
- 原圖 vs 重建圖
- VAE latent space
- VAE 生成圖片
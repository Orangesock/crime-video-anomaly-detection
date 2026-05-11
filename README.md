# Crime Video Anomaly Detection (Two-Stream Bi-LSTM)

An advanced computer vision pipeline achieving **84.52% AUC** on the **UCF-Crime** dataset. This system utilizes weakly supervised learning to detect anomalous events (theft, assault, accidents) in surveillance footage by analyzing both spatial appearance and temporal motion.

## 🚀 Performance
* **AUC-ROC:** 84.52%
* **Architecture:** Two-Stream Feature Fusion (RGB + Optical Flow)
* **Dataset:** UCF-Crime (Training on RGB10-crop and RAFT Flow features)

## 🧠 Technical Architecture

### 1. Two-Stream Feature Extraction
To capture both "what things look like" and "how they move," the model processes two distinct inputs:
* **Appearance Stream (RGB):** Utilizes I3D features extracted from 10-crop video frames (center + 4 corners + flips), averaged to a 1024-dimensional vector per segment.
* **Motion Stream (Flow):** Incorporates **RAFT (Recurrent All-Pairs Field Transforms)** optical flow features [1024-dim] to capture high-resolution temporal dynamics.
* **Temporal Granularity:** Videos are sampled into **64 segments** for long-range temporal modeling.

### 2. Dual-Branch Bi-LSTM with Attention
The core architecture (`AnomalyDetector64`) consists of:
* **Bidirectional LSTMs:** Separate branches for RGB and Flow to learn forward and backward temporal dependencies.
* **Attention Fusion:** A learned attention mechanism that weights specific video segments based on their probability of containing an anomaly.
* **Feature Normalization:** Dynamic z-score normalization of combined 2048-dim features to stabilize MIL training.

### 3. Weakly Supervised Learning (MIL Loss)
Since surveillance videos often only have video-level labels (not frame-by-frame), the model is trained using **Multiple Instance Learning**:
* **Top-k Pooling:** The loss function identifies the top $k$ most suspicious segments to represent the video-level prediction.
* **Smoothness Constraint:** A regularization term that encourages temporal consistency, preventing "jittery" anomaly scores.
* **Sparsity Constraint:** Encourages the model to isolate anomalies within short windows.

## 🛠️ Tech Stack
* **Core:** PyTorch, Torchvision
* **Optical Flow:** RAFT
* **Metrics:** Scikit-learn (AUC, Precision-Recall)
* **Deployment:** Gradio (Real-time MP4 Anomaly Timeline visualization)

## 📂 Repository Structure
* `crime_detection.ipynb`: The complete end-to-end pipeline (Data loading, Model definition, MIL training, and Evaluation).
* `ucf_threshold.txt`: Optimized decision thresholds for the 84.52% AUC benchmark.
* `.gitignore`: Configured to exclude heavy `.pth` weights and `.zip` datasets.

## 🖥️ Usage & Inference
The project includes a **Gradio Web Interface** for real-time MP4 analysis. 
1. The app extracts I3D and RAFT features from a raw upload.
2. The model generates a frame-by-frame "Anomaly Score."
3. A dynamic **Anomaly Timeline** is rendered, flagging suspicious segments where the score exceeds the tuned threshold.

## 📈 Evaluation Results
The model was evaluated on the full UCF-Crime test set, demonstrating robust performance across diverse anomaly classes including Shoplifting, Road Accidents, and Fighting.

| Metric | Score |
| :--- | :--- |
| **AUC** | **84.52%** |
| **Accuracy** | 79.1% |
| **F1-Score** | 0.81 |
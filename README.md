# HAR Model - Human Activity Recognition

A deep learning model for Human Activity Recognition (HAR) using MobileNet and GRU architectures.

## Overview

This project implements activity recognition using:
- **MobileNet**: Efficient CNN architecture for feature extraction
- **GRU**: Recurrent Neural Network for temporal sequence modeling

## Datasets

The model is trained on:
1. **UCI HAR Dataset** - UCI-HAR Dataset/
2. **WISDM Dataset** - WISDM-Dataset-2021/

## Project Structure

```
├── model_mobilenet_gru.py      # Core model architecture
├── train_uci_mobilenet.py      # UCI dataset training script
├── train_wisdm_mobilenet.py    # WISDM dataset training script
├── requirements.txt             # Python dependencies
├── DATASET/                     # Datasets directory
│   ├── UCI-HAR Dataset/
│   └── WISDM-Dataset-2021/
└── README.md
```

## Requirements

```
numpy==1.24.4
pandas==2.0.3
scikit-learn==1.3.2
tensorflow==2.13.0
matplotlib==3.7.3
seaborn==0.12.2
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd HAR-Model

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Train on UCI HAR Dataset
```bash
python train_uci_mobilenet.py
```

### Train on WISDM Dataset
```bash
python train_wisdm_mobilenet.py
```

## Model Architecture

The MobileNet-GRU model combines:
- Depthwise separable convolutions for efficient feature extraction
- Batch normalization and ReLU activations
- GRU layers for sequence learning
- Dense layers with dropout for classification

## Author

Created for HAR research and development.

## License

MIT License

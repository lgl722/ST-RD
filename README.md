# Spatiotemporal Reverse Distillation with Memory-Augmented Pseudo-Anomaly Learning for Unsupervised Video Anomaly Detection

Official PyTorch implementation of **Spatiotemporal Reverse Distillation with Memory-Augmented Pseudo-Anomaly Learning for Unsupervised Video Anomaly Detection**.

This repository provides the code for unsupervised video anomaly detection based on spatiotemporal reverse distillation. The proposed method uses a frozen I3D teacher encoder to extract multi-scale spatiotemporal features, and trains a student decoder to reconstruct the teacher features through a one-class bottleneck embedding module and a memory module.

To enhance anomaly discrimination without using real anomalous samples during training, temporally shuffled pseudo-anomalous clips are generated from normal clips. During inference, frame-level anomaly scores are obtained by measuring the discrepancy between teacher and student features, followed by a foreground-guided scoring strategy.

The proposed method is evaluated on two widely used video anomaly detection datasets, **UCSD Ped2** and **CUHK Avenue**, achieving frame-level AUC scores of **96.51%** and **91.09%**, respectively.
## Overview

The proposed framework is designed for unsupervised video anomaly detection under the one-class learning setting, where only normal videos are available during training.

The overall framework consists of the following key components:

- **Pseudo-Anomaly Generation**  
  Temporally shuffled pseudo-anomalous clips are generated from normal clips to simulate abnormal temporal patterns and provide explicit negative supervision.

- **I3D Teacher Encoder**  
  A pretrained I3D network is used as the frozen teacher encoder to extract multi-scale spatiotemporal features from input video clips.

- **One-Class Bottleneck Embedding Module (OCBE)**  
  The OCBE module fuses and compresses multi-scale teacher features into a compact bottleneck representation, encouraging the model to focus on normal spatiotemporal patterns.

- **Memory Module**  
  A memory module is introduced to store normal spatiotemporal prototypes and constrain the reconstruction process through memory retrieval.

- **Student Decoder**  
  The student decoder reconstructs multi-scale teacher features from the memory-enhanced bottleneck representation.

- **Foreground-Guided Anomaly Scoring**  
  During inference, multi-scale teacher-student feature discrepancies are combined with foreground-guided scoring to reduce background interference and generate frame-level anomaly scores.
  ## Framework

The overall architecture of the proposed method is shown below.

![Overall Framework](framework.png)

The framework follows a spatiotemporal reverse distillation paradigm. During training, normal clips and temporally shuffled pseudo-anomalous clips are fed into the frozen I3D teacher encoder to extract multi-scale spatiotemporal features. The teacher features are then processed by the one-class bottleneck embedding module, memory module, and student decoder.

The normal path encourages the student decoder to reconstruct teacher features of normal clips, while the pseudo-anomaly path enlarges the discrepancy between normal and temporally disrupted patterns. During inference, pseudo-anomaly generation is disabled, and anomaly scores are computed from multi-scale teacher-student feature discrepancies with foreground-guided scoring.
## Project Structure

```text
ST-RD/
├── I3D_model.py                 # I3D teacher encoder for multi-scale spatiotemporal feature extraction
├── model.py                     # OCBE module and student decoder
├── memory.py                    # Memory module for normal spatiotemporal prototype retrieval
├── loss.py                      # Loss functions and feature discrepancy computation
├── data.py                      # Dataset loading and pseudo-anomaly generation
├── train.py                     # Training script
├── test.py                      # Evaluation script
├── utils.py                     # Utility functions
├── frame_labels_ped2.npy        # Frame-level labels for UCSD Ped2
├── frame_labels_avenue.npy      # Frame-level labels for CUHK Avenue
├── framework.png                # Overall framework figure
└── README.md
```

## Environment

The code was tested with the following environment:

```text
Python 3.10.20
PyTorch 2.0.0 + CUDA 11.8
TorchVision 0.15.1 + CUDA 11.8
OpenCV-Python 4.13.0.92
NumPy 1.26.4
Scikit-learn 1.7.2
SciPy 1.15.3
Tqdm 4.67.3
TensorBoard 2.20.0
```

A CUDA-enabled GPU is recommended. Some scripts use CUDA for model training and inference, so CPU-only execution may require manually changing device-related code.

## Installation

```bash
conda create -n ST-RD python=3.10.20 -y
conda activate ST-RD

# Install PyTorch according to CUDA 11.8
pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install numpy==1.26.4 opencv-python==4.13.0.92 scikit-learn==1.7.2 scipy==1.15.3 tqdm==4.67.3 tensorboard==2.20.0
```

If your CUDA version is different, please install the corresponding PyTorch build from the official PyTorch installation guide.
## Dataset Preparation

This repository supports the following video anomaly detection datasets:

- UCSD Ped2
- CUHK Avenue

If you need to download the datasets, these resources may be helpful:

- UCSD Ped2 [[Dataset](http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz)]
- CUHK Avenue [[Dataset](http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip)]

Please download the datasets from their official sources and organize the extracted frames as follows:

```text
ST-RD/
├── UCSDped2/
│   ├── Train/
│   │   ├── 001/
│   │   ├── 002/
│   │   └── ...
│   └── Test/
│       ├── 001/
│       ├── 002/
│       └── ...
│
├── Avenue/
│   ├── Train/
│   │   ├── 01/
│   │   ├── 02/
│   │   └── ...
│   └── Test/
│       ├── 01/
│       ├── 02/
│       └── ...
│
├── frame_labels_ped2.npy
├── frame_labels_avenue.npy
├── train.py
├── test.py
└── README.md
```

Each subfolder contains extracted video frames.

For example:

```text
UCSDped2/Train/001/001.tif
UCSDped2/Train/001/002.tif
UCSDped2/Train/001/003.tif
...

Avenue/Train/01/0001.jpg
Avenue/Train/01/0002.jpg
Avenue/Train/01/0003.jpg
...
```

The frame-level ground-truth labels used for evaluation are provided in this repository:

```text
frame_labels_ped2.npy
frame_labels_avenue.npy
```

During training, only normal videos from the training set are used. During testing, frame-level anomaly scores are computed and evaluated using frame-level AUC.
## Pretrained Model

The proposed method uses a pretrained I3D network as the frozen teacher encoder.

Please download the pretrained I3D weight file from the following link:

- I3D RGB ImageNet pretrained model [[Download](https://github.com/piergiaj/pytorch-i3d/blob/master/models/rgb_imagenet.pt)]

After downloading, place the weight file in the project root directory:

```text
ST-RD/
├── I3D_rgb_imagenet.pt
├── train.py
├── test.py
├── I3D_model.py
└── README.md
```

The expected pretrained weight file name is:

```text
I3D_rgb_imagenet.pt
```

If the downloaded file name is `rgb_imagenet.pt`, please rename it to:

```text
I3D_rgb_imagenet.pt
```

During training, the I3D teacher encoder is fixed and only used for multi-scale spatiotemporal feature extraction.
## Training

### UCSD Ped2

```bash
python train.py --dataset_type ped2 --lambda_pseudo 1.0
```

### CUHK Avenue

```bash
python train.py --dataset_type avenue --lambda_pseudo 0.1
```

The default training settings are used in the code, including batch size, learning rate, number of epochs, memory size, and hard-shrinkage threshold.

The trained checkpoints will be saved in:

```text
checkpoints/
```

## Evaluation

Before evaluation, please set the checkpoint path and dataset type in `test.py`.

### UCSD Ped2

```bash
python test.py
```

### CUHK Avenue

```bash
python test.py
```

For CUHK Avenue, please modify the following settings in `test.py` before running:

```python
data_dir = os.path.join("Avenue", "Test")
dataset_type = "avenue"
ckp_dir = "path/to/your/avenue/checkpoint.pth"
```
## Method Pipeline

The core workflow of this repository is:

1. Convert surveillance videos into frame sequences.
2. Sample 16-frame video clips as network inputs.
3. Generate pseudo-anomalous clips by randomly shuffling the temporal order of normal clips.
4. Use a frozen I3D teacher encoder to extract multi-scale spatiotemporal features.
5. Fuse and compress teacher features through the one-class bottleneck embedding module.
6. Retrieve normal spatiotemporal prototypes from the memory module.
7. Reconstruct multi-scale teacher features through the student decoder.
8. Compute anomaly scores according to the discrepancy between teacher features and reconstructed student features.
9. Apply foreground-guided temporal anomaly scoring to reduce background interference.
10. Evaluate the detection performance using frame-level ROC-AUC.

## Acknowledgement

This implementation is developed for research on unsupervised video anomaly detection. The project is built upon spatiotemporal reverse distillation, memory-augmented normality modeling, pseudo-anomaly generation, and foreground-guided anomaly scoring.

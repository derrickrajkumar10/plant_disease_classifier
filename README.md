# Plant Disease Detection using CNN

A Convolutional Neural Network built from scratch in PyTorch to classify plant leaf images into 38 disease categories using the PlantVillage dataset.

## What it does

Takes an image of a plant leaf and predicts whether it is healthy or diseased, and if diseased, identifies the specific disease. For example: `Tomato___Late_blight`, `Apple___healthy`, `Corn_(maize)___Common_rust_`.

## Dataset

PlantVillage dataset from Kaggle — 54,000+ RGB images across 38 classes.

Downloaded using kagglehub:
```python
import kagglehub
path = kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")
```

Split: 70% train / 15% validation / 15% test.

## Model Architecture

4 convolutional blocks followed by 2 fully connected layers. Built entirely from scratch using `nn.Module` — no pretrained weights.

```
Input:           256x256x3
Conv+ReLU+Pool:  128x128x32
Conv+ReLU+Pool:  64x64x64
Conv+ReLU+Pool:  32x32x128
Conv+ReLU+Pool:  16x16x256
Flatten:         65536
FC + Dropout:    1024
Output:          38
```

Filters double each block to compensate for spatial reduction after pooling. Padding=1 on all conv layers preserves spatial size through convolution — only pooling shrinks the feature map.

## Results

| Metric | Value |
|--------|-------|
| Validation Accuracy | 94.49% |
| Test Accuracy | 94.12% |
| Epochs | 5 |

## Hyperparameter Tuning

| Optimizer | Learning Rate | Val Accuracy |
|-----------|--------------|--------------|
| Adam | 0.001 | 94.63% |
| Adam | 0.0001 | 93.20% |
| SGD (momentum=0.9) | 0.001 | 88.02% |
| RMSProp | 0.001 | 95.21% |

Best: RMSProp at lr=0.001.

## Requirements

```
torch
torchvision
kagglehub
matplotlib
scikit-learn
seaborn
pillow
numpy
```

## How to run

Open `plant-disease-classifier.ipynb` in VS Code or Jupyter and run cells in order. Requires a CUDA-capable GPU for reasonable training times.

## Notes

- Perfect precision/recall/F1 on test set is likely due to near-duplicate images across train/test splits in PlantVillage — a known dataset limitation
- Real-world field photos perform worse than dataset images due to domain shift (different backgrounds, lighting, multiple leaves in frame)

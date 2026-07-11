# ADE20K Semantic Segmentation: U-Net from Scratch vs Pretrained Encoder

This project implements and compares two U-Net-based semantic segmentation models on the ADE20K SceneParse150 dataset.

The main goal is to compare training a semantic segmentation model completely from scratch with using transfer learning through an ImageNet-pretrained encoder.

## Project Overview

Semantic segmentation is a dense prediction task where the model assigns a class label to every pixel in an image.

In this project, each input image is mapped to a pixel-level segmentation mask with 150 semantic classes.

Two models were trained and compared:

1. **U-Net from scratch**
   - custom U-Net implemented manually in PyTorch
   - encoder, decoder, bottleneck, and skip connections trained from random initialization

2. **U-Net with pretrained encoder**
   - U-Net architecture with a ResNet18 encoder pretrained on ImageNet
   - decoder and segmentation head trained on ADE20K

## Environment

The project was trained in the following environment:

| Component | Version |
|---|---|
| Python | 3.12.13 |
| PyTorch | 2.5.1+cu124 |
| Torchvision | 0.20.1+cu124 |
| CUDA | 12.4 |
| GPU | NVIDIA GeForce GTX 1060 6GB |
| NumPy | 2.5.1 |
| Matplotlib | 3.11.0 |
| Pillow | 12.3.0 |
| tqdm | 4.68.3 |
| requests | 2.34.2 |
| segmentation-models-pytorch | 0.5.0 |

## Dataset

The project uses the ADE20K SceneParse150 dataset.

Dataset summary:
- around 20,000 training images
- around 2,000 validation images
- 150 semantic classes
- indoor and outdoor scene segmentation

Dataset structure:
data/  
└── ADEChallengeData2016/  
    ├── images/  
    │   ├── training/  
    │   └── validation/  
    └── annotations/  
        ├── training/  
        └── validation/  
 

Each image has a corresponding segmentation mask.

The original ADE20K masks were converted as follows:
- original label 0      -> ignore_index = 255
- original labels 1-150 -> model labels 0-149
 

This conversion is required because `CrossEntropyLoss` expects class labels in the range `0 ... num_classes - 1`.

## Remote Training Setup

The project was developed using a remote training workflow.

The Jupyter Notebook interface was opened on a local laptop, while the dataset storage and model training were performed on a personal server.

Workflow:  
Local laptop:
- Jupyter Notebook interface
- code editing
- result inspection

Remote server:
- ADE20K dataset storage
- PyTorch environment
- CUDA training
- model checkpoints
- generated results

This allowed the training process to run on the server GPU while keeping the notebook workflow accessible from the laptop.

## Model 1: U-Net from Scratch

The first model is a custom U-Net implemented from scratch using PyTorch.

Architecture components:

- double convolution blocks
- encoder blocks
- bottleneck block
- decoder blocks
- skip connections
- final 1x1 convolution classifier

The model output shape is:
- [B, 150, H, W]
 

where each channel represents one ADE20K class.

All weights were initialized randomly and trained directly on ADE20K.

## Model 2: U-Net with Pretrained Encoder

The second model uses a U-Net architecture with an ImageNet-pretrained ResNet18 encoder.

Model structure:
- Encoder: ResNet18 pretrained on ImageNet
- Decoder: U-Net decoder trained on ADE20K
- Head:    segmentation classifier for 150 ADE20K classes

Only the encoder is pretrained.  
The decoder and segmentation head are trained for ADE20K semantic segmentation.

This setup tests the effect of transfer learning on a complex multi-class segmentation task.

## Training Details

Both models were trained using the same segmentation dataset and evaluation metrics.

Training setup:

| Component | Value |
|---|---|
| Task | Multi-class semantic segmentation |
| Dataset | ADE20K SceneParse150 |
| Number of classes | 150 |
| Image size | 256x256 |
| Loss function | CrossEntropyLoss |
| Optimizer | AdamW |
| Metrics | Pixel Accuracy, Mean IoU |
| Ignore index | 255 |

The training loop supports checkpoint resume.

Checkpoints:

models/  
├── unet_ade20k_last.pth  
└── unet_ade20k_best.pth  

models_pretrained/  
├── unet_resnet18_ade20k_last.pth  
└── unet_resnet18_ade20k_best.pth  
 

The `last` checkpoint stores the latest completed epoch.  
The `best` checkpoint stores the model with the best validation mIoU.

## Results

### Final Comparison

| Model | Epochs | Validation Loss | Validation Pixel Accuracy | Validation mIoU |
|---|---:|---:|---:|---:|
| U-Net from scratch | 30 | 1.6197 | 0.6018 | 0.1103 |
| U-Net + pretrained ResNet18 encoder | 15 | 1.2236 | 0.7029 | 0.1510 |

The pretrained U-Net achieved better validation performance even though it was trained for fewer epochs.

### Key Result

The pretrained encoder improved performance from:

 
Scratch U-Net:  
Validation pixel accuracy: 60.18%  
Validation mIoU:           0.1103  

Pretrained U-Net:  
Validation pixel accuracy: 70.29%  
Validation mIoU:           0.1510  
 

This shows that ImageNet-pretrained visual features improve both convergence speed and segmentation quality.

## Training Curves

### Loss Curve

![Loss Curve](results/loss_curve.png)

### Pixel Accuracy Curve

![Pixel Accuracy Curve](results/pixel_accuracy_curve.png)

### mIoU Curve

![mIoU Curve](results/miou_curve.png)

## Prediction Examples

Prediction examples are saved in: 
- results/prediction_examples/  
 
Each saved image contains:
- Input image | Ground truth mask | Predicted mask | Error map


Example:

![Prediction Example](results/prediction_examples/example_00.png)

## Error Analysis

The scratch U-Net learned meaningful segmentation patterns, but it struggled with:

- small objects
- rare classes
- thin structures
- object boundaries
- visually similar scene regions
- classes with low pixel frequency

This is expected because ADE20K is a difficult 150-class dataset, and the scratch model had to learn all visual features from random initialization.

The pretrained U-Net performed better because the ResNet18 encoder already contained useful visual representations such as:

- edges
- textures
- shapes
- object parts
- high-level image patterns

## Per-Class IoU Analysis

Per-class metrics are saved in:
- results/per_class_metrics.csv

The file contains:
- class_id
- class_name
- ground truth pixel count
- predicted pixel count
- IoU
- class accuracy
 

This analysis helps identify which ADE20K classes were learned well and which classes were difficult.

## Project Structure

Recommended repository structure:  
ADE20K-Semantic-Segmentation/  
├── notebook.ipynb  
├── README.md  
├── requirements.txt  
├── .gitignore  
├── results/  
│   ├── loss_curve.png  
│   ├── pixel_accuracy_curve.png  
│   ├── miou_curve.png  
│   ├── per_class_metrics.csv  
│   ├── metrics_summary.json  
│   └── prediction_examples/  
└── models/  
    └── checkpoints are ignored by git  
 
The dataset and model checkpoints are not included in the repository because they are large.

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

Main dependencies:

```text
torch
torchvision
numpy
matplotlib
Pillow
tqdm
requests
segmentation-models-pytorch
```

## How to Run

1. Download and extract ADE20K.
2. Create the custom PyTorch Dataset.
3. Train the scratch U-Net.
4. Evaluate the scratch U-Net.
5. Train the pretrained U-Net.
6. Compare both models.
7. Save training curves and prediction examples.

The notebook contains the full workflow.

## Main Conclusion

The custom U-Net from scratch successfully learned semantic segmentation patterns on ADE20K, reaching:
- Validation pixel accuracy: 0.6018
- Validation mIoU:           0.1103


The U-Net with an ImageNet-pretrained ResNet18 encoder achieved better results:
- Validation pixel accuracy: 0.7029
- Validation mIoU:           0.1510
 

The pretrained model performed better despite training for fewer epochs.

This demonstrates that transfer learning is highly useful for semantic segmentation, especially on complex datasets with many classes and limited training resources.

## Skills Demonstrated

This project demonstrates practical computer vision and deep learning skills:

- semantic segmentation
- custom PyTorch Dataset
- mask preprocessing
- U-Net implementation from scratch
- transfer learning
- checkpoint-based training
- validation metrics
- pixel accuracy
- mean IoU
- per-class IoU
- error analysis
- prediction visualization
- remote GPU training workflow

## Final Note

This project represents a complete junior-level computer vision segmentation pipeline.

It goes beyond simple model inference by including custom model implementation, full training, evaluation, comparison, visualization, and result analysis.
# ASL Recognition with Explainable AI

This project explores how a deep learning model can recognize American Sign Language (ASL) alphabet signs from a live webcam feed and explain its decisions through visual attention maps. It combines computer vision, transfer learning, and Explainable AI to move beyond "black box" predictions and toward a more trustworthy and interpretable system.

## Project overview

The goal of this work was not only to build a classifier that performs well, but also to understand the weaknesses of a model in a real-world setting. The project started with a simple baseline and evolved into a more robust setup that pays attention to data quality, preprocessing, and model interpretability.

## Why this project matters

- A high training accuracy does not guarantee strong real-world performance.
- Webcam-based inference introduces practical issues such as mirror effects, background noise, and inconsistent hand positioning.
- Explainable AI helps verify whether the model is looking at the relevant hand features rather than irrelevant parts of the frame.

## Dataset

This project uses the Akash Nagraj ASL dataset, which includes alphabet signs and related classes such as `del`, `nothing`, and `space`. The work focuses on building a system that can generalize from training data to live, real-world input.

## Experiment journey

### Experiment 1: Baseline approach

The first experiment was a straightforward transfer-learning setup built around a ResNet-based classifier. It helped establish a starting point, but it also exposed important issues:

- A naive train/test split allowed strong frame-to-frame similarity between samples, which caused leakage.
- The webcam feed was mirrored for the user, but the model received the mirrored input directly, which disrupted spatial orientation.
- The result was a model that looked strong on paper but was less reliable in live inference.

### Experiment 2: Improved system

The second experiment addressed these problems by improving the training and inference pipeline:

- Better data handling to reduce leakage and make evaluation more realistic.
- A stronger preprocessing flow for webcam input.
- A more careful approach to mirror handling so the model receives data in a consistent orientation.
- Grad-CAM-based visualization to inspect the model's attention during inference.

## Tech stack

- Python
- PyTorch
- Torchvision
- OpenCV
- Matplotlib
- Pillow
- PyTorch Grad-CAM
- Jupyter Notebook

## Model architecture

The system uses a ResNet-50 backbone with transfer learning. The pretrained network is adapted for ASL classification by replacing the final classifier head and training it for the target classes.

```mermaid
flowchart LR
    A[Webcam frame] --> B[Region of interest crop]
    B --> C[Mirror correction]
    C --> D[Resize and normalization]
    D --> E[ResNet-50 classifier]
    E --> F[Predicted sign]
    E --> G[Grad-CAM heatmap]
```

## Explainable AI

A key part of this project is the use of Grad-CAM to visualize which regions of the image influence the model's prediction. This is especially valuable for debugging and for showing that the model is focusing on the hand region rather than unrelated image features.

## Repository structure

- `main` branch: the more complete and successful implementation in `experiments/exp2`
- `exp1-archive` branch: the earlier baseline kept for reference and comparison

## Getting started

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place the trained model file at `experiments/exp2/ASL2_model.pth`.
4. Run the main webcam demo:
   ```bash
   python experiments/exp2/webcam_test.py
   ```
5. To inspect feature maps and visualizations, run:
   ```bash
   python experiments/exp2/feature_extraction.py
   ```

## Future direction

Possible next steps include:

- Optimizing the model for lower-end devices and edge hardware
- Extending the system from isolated alphabet letters to continuous sign recognition
- Adding richer explainability tools for real-time debugging

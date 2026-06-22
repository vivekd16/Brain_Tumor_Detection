---
title: Brain Tumor Detection
emoji: 🧠
colorFrom: red
colorTo: yellow
sdk: gradio
app_file: app.py
pinned: false
---

# Brain Tumor MRI Detection

**[🚀 Try the Live Gradio Demo on Hugging Face](https://huggingface.co/spaces/Vivek6041/Brain_Tumor_Detection)**

*Note: You can try out the interface and access the trained model files directly from the Hugging Face Space linked above.*

This project classifies brain MRI images into four classes:

- glioma
- meningioma
- notumor
- pituitary

The repository contains completed notebook experiments for a custom CNN, frozen ResNet18, fine-tuned ResNet18, and fine-tuned ViT. The best saved model is the fine-tuned ViT checkpoint at `models/best_vit_model.pth`.

## Project Status

The modeling phase is complete. The project now also includes reusable Python modules, an evaluation script, a single-image prediction script, and a Gradio interface.

## Dataset

Expected dataset layout:

```text
brain-tumor-mri-dataset/
  Training/
    glioma/
    meningioma/
    notumor/
    pituitary/
  Testing/
    glioma/
    meningioma/
    notumor/
    pituitary/
```

Current local dataset summary:

| Split | Images |
|---|---:|
| Training | 5,600 |
| Testing | 1,600 |

Each split is balanced across the four classes.

## Results

The comparison notebook reports these saved-checkpoint results:

| Model | Test Accuracy | AUC | Macro F1 | Glioma F1 |
|---|---:|---:|---:|---:|
| Custom CNN | 80.81% | 0.95 | 0.80 | 0.70 |
| Frozen ResNet18 | 84.94% | 0.97 | 0.85 | 0.77 |
| Fine-tuned ResNet18 | 85.50% | 0.97 | 0.85 | 0.77 |
| Fine-tuned ViT | 92.88% | 0.99 | 0.93 | 0.87 |

Best model: Fine-tuned ViT.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

PyTorch installation can depend on your CUDA version. If the generic install does not match your system, install `torch` and `torchvision` using the command from the official PyTorch selector, then install the remaining packages from `requirements.txt`.

The Grad-CAM notebook dependency is listed as `grad-cam` in `requirements.txt`; it is imported in Python as `pytorch_grad_cam`.

## Run the Gradio App

```bash
python app.py
```

The app loads all four saved checkpoints and lets you upload an MRI image to compare each model's prediction. By default it runs at:

```text
http://127.0.0.1:7861
```

## Predict One Image

```bash
python predict.py path/to/image.jpg
```

To force CPU:

```bash
python predict.py path/to/image.jpg --cpu
```

## Evaluate Saved Models

```bash
python evaluate.py
```

To force CPU:

```bash
python evaluate.py --cpu
```

## Train a Model

The original training work is preserved in the notebooks. A script entry point is also available:

```bash
python train.py --model vit --epochs 10 --output models/new_vit_model.pth
```

Supported model choices:

- `cnn`
- `resnet18`
- `vit`

## Important Files

- `app.py`: Gradio interface.
- `predict.py`: command-line single-image prediction.
- `evaluate.py`: saved-model comparison on the testing set.
- `train.py`: reusable training script.
- `src/models.py`: model definitions.
- `src/inference.py`: checkpoint loading and prediction logic.
- `model_comparison.ipynb`: notebook comparison of all saved models.

## Limitations

This project is an educational computer vision classifier. It should not be used for medical diagnosis. Real clinical use would require external validation, explainability review, calibration, monitoring, and approval by qualified medical professionals.

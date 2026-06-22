from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .config import BEST_MODEL_PATH, CLASS_NAMES
from .data import image_transforms
from .models import build_model, load_checkpoint


def get_device(prefer_cuda=True):
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_inference_model(model_path=BEST_MODEL_PATH, model_name="vit", device=None):
    device = device or get_device()
    model = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=False)
    return load_checkpoint(model, Path(model_path), device), device


def reshape_transform(tensor, height=14, width=14):
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result


def predict_image(image, model, device, model_name="vit", class_names=CLASS_NAMES):
    if image is None:
        raise ValueError("No image was provided.")

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    image = image.convert("RGB")
    
    # Original image for overlay, normalized to [0,1]
    rgb_img = np.float32(image.resize((224, 224))) / 255
    
    tensor = image_transforms()(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    scores = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    prediction = max(scores, key=scores.get)
    prediction_idx = class_names.index(prediction)

    # GradCAM integration
    target_layers = []
    normalized_name = model_name.lower().replace("_", "-")
    use_reshape = False

    if normalized_name in {"custom-cnn", "cnn"}:
        target_layers = [model.conv3]
    elif normalized_name in {"resnet18", "frozen-resnet18", "finetuned-resnet18"}:
        target_layers = [model.layer4[-1]]
    elif normalized_name in {"vit", "vit-b-16", "finetuned-vit"}:
        target_layers = [model.encoder.layers.encoder_layer_11.ln_1]
        use_reshape = True

    cam = GradCAM(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_transform if use_reshape else None
    )

    targets = [ClassifierOutputTarget(prediction_idx)]
    
    grayscale_cam = cam(input_tensor=tensor, targets=targets)
    grayscale_cam = grayscale_cam[0, :]
    
    visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    heatmap_image = Image.fromarray(visualization)

    return prediction, scores, heatmap_image


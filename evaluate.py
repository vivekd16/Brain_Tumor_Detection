import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, roc_auc_score
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, CLASS_NAMES, MODELS_DIR, TEST_DIR
from src.data import image_folder
from src.inference import get_device
from src.models import BrainTumorCNN, build_resnet18, build_vit_b16, load_checkpoint


MODEL_SPECS = {
    "Custom CNN": ("custom_cnn_final_model.pth", lambda: BrainTumorCNN(num_classes=len(CLASS_NAMES))),
    "Frozen ResNet18": ("frozen_resnet18_final_model.pth", lambda: build_resnet18(num_classes=len(CLASS_NAMES))),
    "Fine-tuned ResNet18": ("finetuned_resnet18_final_model.pth", lambda: build_resnet18(num_classes=len(CLASS_NAMES))),
    "Fine-tuned ViT": ("best_vit_model.pth", lambda: build_vit_b16(num_classes=len(CLASS_NAMES))),
}


def evaluate_model(model, loader, device):
    labels_out = []
    preds_out = []
    probs_out = []

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)

            labels_out.extend(labels.numpy())
            preds_out.extend(preds.cpu().numpy())
            probs_out.extend(probs.cpu().numpy())

    labels_out = np.array(labels_out)
    preds_out = np.array(preds_out)
    probs_out = np.array(probs_out)

    report = classification_report(
        labels_out,
        preds_out,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    auc = roc_auc_score(labels_out, probs_out, multi_class="ovr")
    return {
        "test_acc": (preds_out == labels_out).mean() * 100,
        "auc": auc,
        "macro_f1": report["macro avg"]["f1-score"],
        "glioma_f1": report["glioma"]["f1-score"],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved brain tumor detection models.")
    parser.add_argument("--test-dir", default=str(TEST_DIR), help="Path to the testing dataset folder.")
    parser.add_argument("--models-dir", default=str(MODELS_DIR), help="Path to saved model checkpoints.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = parser.parse_args()

    device = get_device(prefer_cuda=not args.cpu)
    dataset = image_folder(Path(args.test_dir), train=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Using device: {device}")
    print(f"Classes: {dataset.classes}")
    print(f"{'Model':<24} {'Test Acc':>10} {'AUC':>8} {'Macro F1':>10} {'Glioma F1':>11}")
    print("-" * 78)

    results = {}
    for model_label, (filename, builder) in MODEL_SPECS.items():
        checkpoint = Path(args.models_dir) / filename
        if not checkpoint.exists():
            print(f"{model_label:<24} missing checkpoint: {checkpoint}")
            continue
        model = load_checkpoint(builder(), checkpoint, device)
        results[model_label] = evaluate_model(model, loader, device)
        row = results[model_label]
        print(
            f"{model_label:<24} {row['test_acc']:>9.2f}% "
            f"{row['auc']:>8.2f} {row['macro_f1']:>10.2f} {row['glioma_f1']:>11.2f}"
        )

    if results:
        best = max(results, key=lambda name: results[name]["test_acc"])
        print("-" * 78)
        print(f"Best by test accuracy: {best} ({results[best]['test_acc']:.2f}%)")


if __name__ == "__main__":
    main()


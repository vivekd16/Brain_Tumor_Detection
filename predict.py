import argparse

from PIL import Image

from src.config import BEST_MODEL_PATH
from src.inference import load_inference_model, predict_image


def main():
    parser = argparse.ArgumentParser(description="Predict the tumor class for one MRI image.")
    parser.add_argument("image", help="Path to an MRI image.")
    parser.add_argument("--model-path", default=str(BEST_MODEL_PATH), help="Path to a saved ViT checkpoint.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = parser.parse_args()

    model, device = load_inference_model(args.model_path, model_name="vit")
    if args.cpu:
        model, device = load_inference_model(args.model_path, model_name="vit", device="cpu")

    image = Image.open(args.image)
    prediction, scores = predict_image(image, model, device)

    print(f"Prediction: {prediction}")
    for label, score in sorted(scores.items(), key=lambda item: item[1], reverse=True):
        print(f"{label:<10} {score:.4f}")


if __name__ == "__main__":
    main()


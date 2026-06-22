import gradio as gr

from src.config import MODELS_DIR
from src.inference import load_inference_model, predict_image


MODEL_SPECS = [
    ("Custom CNN", "cnn", MODELS_DIR / "custom_cnn_final_model.pth"),
    ("Frozen ResNet18", "resnet18", MODELS_DIR / "frozen_resnet18_final_model.pth"),
    ("Fine-tuned ResNet18", "resnet18", MODELS_DIR / "finetuned_resnet18_final_model.pth"),
    ("Fine-tuned ViT", "vit", MODELS_DIR / "best_vit_model.pth"),
]


loaded_models = []
device = None
for display_name, model_name, model_path in MODEL_SPECS:
    model, device = load_inference_model(model_path, model_name=model_name, device=device)
    loaded_models.append((display_name, model_name, model))


def classify_mri(image):
    rows = []
    label_outputs = []
    heatmap_outputs = []

    for display_name, model_name, model in loaded_models:
        prediction, scores, heatmap = predict_image(image, model, device, model_name=model_name)
        confidence = scores[prediction]
        rows.append([display_name, prediction, f"{confidence * 100:.2f}%"])
        label_outputs.append(scores)
        heatmap_outputs.append(heatmap)

    return [rows, *label_outputs, *heatmap_outputs]


with gr.Blocks(title="Brain Tumor MRI Detection") as demo:
    gr.Markdown(
        "# Brain Tumor MRI Detection\n"
        "Upload a brain MRI image to compare predictions and Grad-CAM heatmaps from all saved models."
    )

    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload brain MRI")
        summary_output = gr.Dataframe(
            headers=["Model", "Prediction", "Confidence"],
            datatype=["str", "str", "str"],
            label="Model Results",
            interactive=False,
        )

    with gr.Row():
        with gr.Column():
            custom_cnn_output = gr.Label(num_top_classes=4, label="Custom CNN Prediction")
            custom_cnn_heatmap = gr.Image(type="pil", label="Custom CNN Grad-CAM", interactive=False)
        with gr.Column():
            frozen_resnet_output = gr.Label(num_top_classes=4, label="Frozen ResNet18 Prediction")
            frozen_resnet_heatmap = gr.Image(type="pil", label="Frozen ResNet18 Grad-CAM", interactive=False)

    with gr.Row():
        with gr.Column():
            finetuned_resnet_output = gr.Label(num_top_classes=4, label="Fine-tuned ResNet18 Prediction")
            finetuned_resnet_heatmap = gr.Image(type="pil", label="Fine-tuned ResNet18 Grad-CAM", interactive=False)
        with gr.Column():
            vit_output = gr.Label(num_top_classes=4, label="Fine-tuned ViT Prediction")
            vit_heatmap = gr.Image(type="pil", label="Fine-tuned ViT Grad-CAM", interactive=False)

    image_input.change(
        fn=classify_mri,
        inputs=image_input,
        outputs=[
            summary_output,
            custom_cnn_output,
            frozen_resnet_output,
            finetuned_resnet_output,
            vit_output,
            custom_cnn_heatmap,
            frozen_resnet_heatmap,
            finetuned_resnet_heatmap,
            vit_heatmap,
        ],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861)

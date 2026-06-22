from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "brain-tumor-mri-dataset"
TRAIN_DIR = DATA_DIR / "Training"
TEST_DIR = DATA_DIR / "Testing"
MODELS_DIR = ROOT_DIR / "models"

IMAGE_SIZE = 224
BATCH_SIZE = 32
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

BEST_MODEL_PATH = MODELS_DIR / "best_vit_model.pth"


import os
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    # Image
    image_size: int = 224
    num_classes: int = 4
    classes: Tuple[str, ...] = ("Normal", "Diabetic_Retinopathy", "Cataract", "Glaucoma")

    # CLAHE
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)

    # ImageNet normalisation
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406)
    std:  Tuple[float, ...] = (0.229, 0.224, 0.225)

    # Model architecture
    model_name:  str = "tf_efficientnetv2_s"
    feat_dim:    int = 1280
    hidden_dim:  int = 512
    dropout1:   float = 0.4
    dropout2:   float = 0.3

    # Checkpoint — override via MODEL_PATH env var
    best_model_path: str = os.getenv(
        "MODEL_PATH", "/home/user/app/checkpoints/best_model.pth"
    )

    # Clinical priority misclassification pairs (pred_idx, true_idx)
    priority_miss_pairs: Tuple[Tuple[int, int], ...] = (
        (0, 1),  # DR   -> Normal
        (0, 3),  # Glaucoma -> Normal
    )


cfg = Config()

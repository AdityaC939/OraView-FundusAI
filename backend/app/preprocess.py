import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

from .config import cfg


def apply_clahe(img_rgb: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=cfg.clahe_tile_grid,
    )
    r, g, b = cv2.split(img_rgb)
    return cv2.merge([r, clahe.apply(g), b])


EVAL_TRANSFORMS = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=cfg.mean, std=cfg.std),
])


def preprocess_bytes(img_bytes: bytes):
    """
    Decode raw image bytes and apply CLAHE + normalisation.
    Returns (tensor (1,3,H,W), orig_rgb uint8 ndarray).
    """
    nparr   = np.frombuffer(img_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img_bgr is None:
        raise ValueError("Could not decode image. Ensure it is a valid image file.")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if img_rgb.ndim == 2:
        img_rgb = np.stack([img_rgb] * 3, axis=-1)

    img_rgb = apply_clahe(img_rgb)
    img_rgb = cv2.resize(img_rgb, (cfg.image_size, cfg.image_size),
                         interpolation=cv2.INTER_CUBIC)
    orig    = img_rgb.copy()
    tensor  = EVAL_TRANSFORMS(Image.fromarray(img_rgb)).unsqueeze(0)
    return tensor, orig

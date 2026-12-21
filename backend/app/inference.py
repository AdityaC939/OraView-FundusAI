import base64
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import cfg
from .model import load_checkpoint, FundusClassifier
from .preprocess import preprocess_bytes
from .gradcam import GradCAM, overlay_cam

_model:  Optional[FundusClassifier] = None
_device: Optional[torch.device]     = None


def load_model(checkpoint_path: str):
    global _model, _device
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _model  = load_checkpoint(checkpoint_path, _device)
    _model.eval()
    print(f"Model loaded on {_device}")


def _get_model() -> FundusClassifier:
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")
    return _model


def predict(img_bytes: bytes) -> Dict:
    model           = _get_model()
    tensor, orig_rgb = preprocess_bytes(img_bytes)
    tensor           = tensor.to(_device).requires_grad_(True)

    with torch.enable_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0]

    pred_idx  = probs.argmax().item()
    conf_pct  = float(probs[pred_idx].item()) * 100
    class_scores = {
        name: round(float(probs[i].item()) * 100, 2)
        for i, name in enumerate(cfg.classes)
    }

    gradcam = GradCAM(model, model.gradcam_target_layer)
    cam     = gradcam.generate(tensor, class_idx=pred_idx)
    gradcam.remove_hooks()

    return {
        "predicted_class":     cfg.classes[pred_idx],
        "predicted_class_idx": int(pred_idx),
        "confidence":          round(conf_pct, 2),
        "class_scores":        class_scores,
        "gradcam_b64":         _to_b64_png(overlay_cam(orig_rgb, cam)),
        "original_b64":        _to_b64_png(orig_rgb),
        "classes":             list(cfg.classes),
        "priority_missed":     pred_idx == 0,
    }


def _to_b64_png(arr: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode("utf-8")

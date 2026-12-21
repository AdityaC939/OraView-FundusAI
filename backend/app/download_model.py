"""
Downloads best_model.pth from a private HF model repo at container startup.

Set these env vars in your HF Space secrets:
  HF_MODEL_REPO  — e.g.  your-username/fundus-ai-weights
  HF_TOKEN       — read-access token (needed for private repos)
"""

import os
from pathlib import Path

from huggingface_hub import hf_hub_download

HF_REPO_ID     = os.getenv("HF_MODEL_REPO", "YOUR-HF-USERNAME/fundus-ai-weights")
MODEL_FILENAME  = "best_model.pth"
LOCAL_CKPT_DIR  = Path("/home/user/app/checkpoints")
LOCAL_CKPT_PATH = LOCAL_CKPT_DIR / MODEL_FILENAME


def download_if_needed() -> str:
    """Download the checkpoint if it isn't already present. Returns local path."""
    if LOCAL_CKPT_PATH.exists():
        print(f"Checkpoint already present at {LOCAL_CKPT_PATH}")
        return str(LOCAL_CKPT_PATH)

    LOCAL_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    token = os.getenv("HF_TOKEN")

    print(f"Downloading model weights from {HF_REPO_ID} ...")
    downloaded = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILENAME,
        local_dir=str(LOCAL_CKPT_DIR),
        token=token,
    )
    print(f"Model saved to {downloaded}")
    return downloaded

import timm
import torch
import torch.nn as nn

from .config import cfg


class FundusClassifier(nn.Module):
    def __init__(self, num_classes: int = cfg.num_classes, pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model(
            cfg.model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(cfg.feat_dim),
            nn.Dropout(cfg.dropout1),
            nn.Linear(cfg.feat_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.BatchNorm1d(cfg.hidden_dim),
            nn.Dropout(cfg.dropout2),
            nn.Linear(cfg.hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        pooled   = self.pool(features)
        return self.head(pooled)

    @property
    def gradcam_target_layer(self) -> nn.Module:
        return self.backbone.conv_head


def load_checkpoint(path: str, device: torch.device) -> FundusClassifier:
    model = FundusClassifier(pretrained=False)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model

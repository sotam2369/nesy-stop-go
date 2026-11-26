"""Full-frame and ground-crop curb features, both from the same camera."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

class CurbFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.project = nn.Sequential(nn.LayerNorm(3072), nn.Linear(3072, 96), nn.GELU(), nn.Dropout(.25))
        self.cls = nn.Embedding(20, 8)
        self.view = nn.Embedding(2, 4)
        self.box = nn.Sequential(nn.Linear(20, 32), nn.GELU(), nn.Linear(32, 32))
        self.head = nn.Sequential(nn.LayerNorm(224), nn.Linear(224, 64), nn.GELU(), nn.Dropout(.25), nn.Linear(64, 1))
        self.approach_guard = nn.Sequential(nn.LayerNorm(224), nn.Linear(224, 64), nn.GELU(), nn.Linear(64, 1))

    def encode(self, x):
        e = self.encoder
        x = e.maxpool(e.relu(e.bn1(e.conv1(x))))
        x = e.layer4(e.layer3(e.layer2(e.layer1(x))))
        # MPS cannot pool uneven bins. Keep the checkpoint's pooling geometry
        # and use CPU for this operation only.
        if x.device.type == 'mps' and (x.shape[-2] % 2 or x.shape[-1] % 3):
            pooled = F.adaptive_avg_pool2d(x.cpu(), (2, 3)).to(x.device)
        else:
            pooled = F.adaptive_avg_pool2d(x, (2, 3))
        return self.project(pooled.flatten(1))

    def forward(self, full, ground):
        bottom, front = self.encode(ground), self.encode(full)
        features = torch.cat([front, bottom, torch.zeros((len(full), 32), device=full.device)], 1)
        prior = torch.sigmoid(self.head(features).squeeze(-1)) * torch.sigmoid(self.approach_guard(features).squeeze(-1))
        return features, prior

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import torchvision.models as models

class P4ResNetClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3  # P4/C4 feature level
        self.layer4 = backbone.layer4
        proj_dim = 256
        self.fc5 = nn.Linear(512, proj_dim)
        self.fc4 = nn.Linear(256, proj_dim)
        self.fc3 = nn.Linear(128, proj_dim)
        #self.emb_fc = nn.Linear(512, EMBED_DIM)
        self.scale_attn = nn.Sequential(
            nn.Linear(proj_dim * 3, 3),
            nn.Softmax(dim=1)
        )

        self.cls = nn.Linear(proj_dim, num_classes)
        #self.fc = nn.Linear(512,1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        f3 = self.layer2(x)
        f4 = self.layer3(f3)
        f5 = self.layer4(f4)
        out = torch.flatten(self.avg_pool(f5), 1)
        logits5 = self.fc5(out)
        
        f4 = torch.flatten(self.avg_pool(f4), 1)
        logits4 = self.fc4(f4)
        f3 = torch.flatten(self.avg_pool(f3), 1)
        logits3 = self.fc3(f3)
        #cat = F.normalize(torch.cat([logits3, logits4, logits5], dim=1),dim=1,p=2)
        cat = torch.cat([logits3, logits4, logits5], dim=1)
        w = self.scale_attn(cat) ##b,3
        fused = (w[:, 0:1] * logits3 +w[:, 1:2] * logits4 +w[:, 2:3] * logits5)

        logits = self.cls(fused)
        return logits, logits5  
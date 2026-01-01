import torch.nn as nn

class VisionEncoder(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, d_model, 3, 2, 1),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.net(x)
        x = x.flatten(2).permute(0, 2, 1)
        return x

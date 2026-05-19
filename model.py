import torch.nn as nn
import torchvision.models as models


class CIFARResNet18(nn.Module):
    """ResNet-18 adapted for 32×32 CIFAR-10 input.

    Replaces the 7×7 / stride-2 stem with a 3×3 / stride-1 conv and
    removes the max-pool layer so spatial resolution is preserved.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        try:
            backbone = models.resnet18(weights=None)
        except TypeError:
            backbone = models.resnet18(pretrained=False)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        backbone.fc = nn.Linear(512, num_classes)
        self.net = backbone

    def forward(self, x):
        return self.net(x)

"""Colorization network of Zhang, Isola & Efros, "Colorful Image Colorization", ECCV 2016.

Re-implemented from the authors' PyTorch port (github.com/richzhang/colorization,
BSD-2-Clause) so the official weights load without installing their package.
Input: L channel (0..100) at 256x256. Output: ab channels (about -110..110).
"""
import torch
from torch import nn


def _block(cin, cout, n, stride_last=1, dilation=1):
    layers = []
    for i in range(n):
        stride = stride_last if i == n - 1 else 1
        layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, stride=stride,
                             padding=dilation, dilation=dilation, bias=True), nn.ReLU(True)]
    layers.append(nn.BatchNorm2d(cout))
    return nn.Sequential(*layers)


class ECCVGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model1 = _block(1, 64, 2, stride_last=2)
        self.model2 = _block(64, 128, 2, stride_last=2)
        self.model3 = _block(128, 256, 3, stride_last=2)
        self.model4 = _block(256, 512, 3)
        self.model5 = _block(512, 512, 3, dilation=2)
        self.model6 = _block(512, 512, 3, dilation=2)
        self.model7 = _block(512, 512, 3)
        self.model8 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1, bias=True), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1, bias=True), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1, bias=True), nn.ReLU(True),
            nn.Conv2d(256, 313, 1, bias=True),
        )
        self.softmax = nn.Softmax(dim=1)
        self.model_out = nn.Conv2d(313, 2, 1, bias=False)
        self.upsample4 = nn.Upsample(scale_factor=4, mode="bilinear")

    def forward(self, l_channel: torch.Tensor) -> torch.Tensor:
        x = (l_channel - 50.0) / 100.0
        for m in (self.model1, self.model2, self.model3, self.model4,
                  self.model5, self.model6, self.model7, self.model8):
            x = m(x)
        return self.upsample4(self.model_out(self.softmax(x))) * 110.0

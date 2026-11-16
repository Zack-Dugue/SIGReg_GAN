import torch
from torch import nn
from torch.nn import functional as F

class ResBlockUp(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_c)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1)

    def forward(self, x):
        h = F.interpolate(F.relu(self.bn1(x)), scale_factor=2, mode='nearest')
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h)))
        return h + self.skip(F.interpolate(x, scale_factor=2, mode='nearest'))


class Generator(nn.Module):
    def __init__(self, z_dim=128, ch=64):
        super().__init__()
        self.z_dim = z_dim
        self.fc = nn.Linear(z_dim, 4 * 4 * 8 * ch)
        self.blocks = nn.Sequential(
            ResBlockUp(8 * ch, 4 * ch),  # 8x8
            ResBlockUp(4 * ch, 2 * ch),  # 16x16
            ResBlockUp(2 * ch, ch),      # 32x32
            ResBlockUp(ch, ch),          # 64x64
        )
        self.bn = nn.BatchNorm2d(ch)
        self.to_rgb = nn.Conv2d(ch, 3, 3, padding=1)

    def forward(self, z):
        x = self.fc(z).view(z.size(0), -1, 4, 4)
        return torch.tanh(self.to_rgb(F.relu(self.bn(self.blocks(x)))))


class FirstResDown(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        h = F.avg_pool2d(self.conv2(h), 2)
        return h + F.avg_pool2d(self.skip(x), 2)


class ResBlockDown(nn.Module):
    def __init__(self, in_c: int, out_c: int, down=True):
        super().__init__()
        self.down = down
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = (nn.Conv2d(in_c, out_c, 1)
                     if in_c != out_c or down else nn.Identity())

    def forward(self, x):
        h = self.conv2(F.relu(self.conv1(F.relu(x))))
        shortcut = self.skip(x)
        if self.down:
            h = F.avg_pool2d(h, 2)
            shortcut = F.avg_pool2d(shortcut, 2)
        return h + shortcut


class Discriminator(nn.Module):
    """Critic with a full-space Gaussian feature representation and diagonal head.

    Critic score: w^T LeakyReLU(gamma * h + beta)
    The penultimate features h, *before* gamma/beta, are SIGReg's input.
    """
    def __init__(self, ch=64, feat_dim=128, negative_slope=0.1):
        super().__init__()
        self.blocks = nn.Sequential(
            FirstResDown(3, ch),
            ResBlockDown(ch, 2 * ch),
            ResBlockDown(2 * ch, 4 * ch),
            ResBlockDown(4 * ch, 4 * ch),
            ResBlockDown(4 * ch, 4 * ch, down=False),
        )
        self.trunk_mlp = nn.Sequential(
            nn.LayerNorm(4 * ch),
            nn.Linear(4 * ch, 2 * ch),
            nn.GELU(),
        )
        self.to_features = nn.Linear(2 * ch, feat_dim)
        self.gamma = nn.Parameter(torch.ones(feat_dim))
        self.beta = nn.Parameter(torch.zeros(feat_dim))
        self.negative_slope = float(negative_slope)
        # No spectrally normalized head; input-gradient control comes from WGAN-GP.
        self.to_logit = nn.Linear(feat_dim, 1, bias=False)

    def forward(self, x):
        h = F.relu(self.blocks(x)).sum(dim=(2, 3))
        features = self.to_features(self.trunk_mlp(h))
        readout = F.leaky_relu(self.gamma * features + self.beta,
                               negative_slope=self.negative_slope)
        scores = self.to_logit(readout).view(-1)
        return scores, features


GENERATORS = {"resnet64": Generator}
CRITICS = {"diag_affine_resnet64": Discriminator}

def make_generator(name, z_dim, channels):
    return GENERATORS[name](z_dim=z_dim, ch=channels)

def make_critic(name, channels, feat_dim, negative_slope):
    return CRITICS[name](ch=channels, feat_dim=feat_dim, negative_slope=negative_slope)

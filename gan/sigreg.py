import torch
from torch import nn
from torch.nn import functional as F

class SIGReg(nn.Module):
    """Full-space sliced Epps-Pulley discrepancy against N(0, I).

    Random projections use their own torch.Generator. This is important for a
    paired ablation: calculating SIGReg must not consume global training RNG.
    """
    def __init__(self, slices=256, knots=17, t_max=3.0):
        super().__init__()
        if knots < 3 or knots % 2 != 1:
            raise ValueError('knots must be odd and >= 3')
        self.slices = slices
        t = torch.linspace(0., t_max, knots)
        dt = t_max / (knots - 1)
        target = torch.exp(-t.square() / 2.)
        weights = torch.full_like(t, 2. * dt)
        weights[0] = dt
        weights[-1] = dt
        self.register_buffer('t', t)
        self.register_buffer('target', target)
        self.register_buffer('weights', weights * target)
        self.projection_rng = None
        self.projection_rng_device = None

    def initialize_rng(self, device, seed):
        self.projection_rng_device = str(device)
        self.projection_rng = torch.Generator(device=device)
        self.projection_rng.manual_seed(int(seed))

    def forward(self, features):
        x = features.float()
        batch, dim = x.shape
        if self.projection_rng is None:
            raise RuntimeError('Initialize the SIGReg projection RNG before training')
        with torch.autocast(device_type=x.device.type, enabled=False):
            dirs = torch.randn(dim, self.slices, device=x.device, dtype=torch.float32,
                               generator=self.projection_rng)
            dirs = F.normalize(dirs, p=2, dim=0, eps=1e-12)
            projected = x @ dirs
            phase = projected.unsqueeze(-1) * self.t
            cos_mean = phase.cos().mean(dim=0)
            sin_mean = phase.sin().mean(dim=0)
            err = (cos_mean - self.target).square() + sin_mean.square()
            return (err * self.weights).sum(dim=-1).mean() * batch


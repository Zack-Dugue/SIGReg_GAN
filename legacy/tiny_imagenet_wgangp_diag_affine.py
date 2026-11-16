#!/usr/bin/env python3
"""Tiny ImageNet WGAN-GP + Muon: diagonal affine / LeakyReLU critic readout.

Two matched arms:
  --arm vanilla : WGAN-GP, no SIGReg anywhere.
  --arm sigreg  : WGAN-GP + full-space real-D and fake-G SIGReg.

The critic is: x -> conv trunk -> h -> gamma*h + beta -> LeakyReLU -> w^T -> score.
SIGReg applies to pre-affine h (never to the activated/scaled representation).
Both arms use exactly the same model, initialization, optimizer, GP, and dataset.
Extra random projections use an independent RNG stream to avoid perturbing the
noise sequences and training minibatch orders between arms.

In Colab, mount Drive and use --save-to-drive; data stays on /content/data.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import zipfile
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, utils
from PIL import Image

# Official CS231n archive; community mirror used if Stanford is inaccessible.
TINY_IMAGENET_URLS = (
    'https://cs231n.stanford.edu/tiny-imagenet-200.zip',
    'https://huggingface.co/datasets/SteveZeyuZhang/Tiny-ImageNet-200/resolve/main/Tiny-ImageNet-200.zip',
)
TINY_IMAGENET_MD5 = '90528d7ca1a48142e341f4ef8d21d0de'


def bf16_amp_enabled(device, args):
    return (device.type == 'cuda' and args.amp and torch.cuda.is_bf16_supported())


ARMS = ('vanilla', 'sigreg')


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda.matmul, 'allow_tf32'):
        torch.backends.cuda.matmul.allow_tf32 = True


def download_tiny_imagenet(data_root: Path, allow_download=True) -> Path:
    """Load already-extracted data, a pre-downloaded ZIP, or fetch archive.

    Supports both the canonical tiny-imagenet-200.zip and an extracted
    data_root/tiny-imagenet-200/ tree. Never silently reuse a broken download.
    """
    data_root.mkdir(parents=True, exist_ok=True)
    ds_root = data_root / 'tiny-imagenet-200'
    if (ds_root / 'train').is_dir() and (ds_root / 'val' / 'val_annotations.txt').is_file():
        return ds_root
    archive = data_root / 'tiny-imagenet-200.zip'
    if not archive.is_file():
        if not allow_download:
            raise FileNotFoundError(f'Missing {archive} and {ds_root}; remove --no-download or supply data.')
        errors = []
        for url in TINY_IMAGENET_URLS:
            try:
                print(f'Downloading Tiny ImageNet from {url}', flush=True)
                torch.hub.download_url_to_file(url, str(archive), progress=True)
                if not zipfile.is_zipfile(archive):
                    raise RuntimeError('Downloaded file is not a ZIP')
                break
            except Exception as exc:
                errors.append(f'{url}: {exc}')
                archive.unlink(missing_ok=True)
        else:
            raise RuntimeError('Tiny ImageNet download failed. You may place the '
                               f'original ZIP in {archive}. Attempts: {errors}')
    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f'Invalid archive at {archive}. Delete and retry.')
    print(f'Extracting {archive} ...', flush=True)
    with zipfile.ZipFile(archive) as z:
        root = data_root.resolve()
        for info in z.infolist():
            target = (root / info.filename).resolve()
            # No zip-slip, symlinks, or out-of-tree files.
            if not target.is_relative_to(root) or (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise RuntimeError(f'Unsafe ZIP entry: {info.filename}')
        z.extractall(root)
    if not (ds_root / 'train').is_dir() or not (ds_root / 'val' / 'val_annotations.txt').is_file():
        raise RuntimeError(f'Archive structure invalid: expected {ds_root}/train and val/val_annotations.txt')
    return ds_root


class TinyImageNetVal(Dataset):
    """Tiny ImageNet validation labels reside in val_annotations.txt, not subfolders."""
    def __init__(self, root: Path, class_to_idx: dict[str, int], transform):
        self.transform = transform
        self.samples = []
        annotation = root / 'val_annotations.txt'
        for line in annotation.read_text().splitlines():
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            filename, wnid = parts[:2]
            if wnid not in class_to_idx:
                raise ValueError(f'Unexpected Tiny ImageNet class in validation: {wnid}')
            self.samples.append((root / 'images' / filename, class_to_idx[wnid]))
        if not self.samples:
            raise RuntimeError(f'No validation annotations found in {annotation}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as im:
            image = self.transform(im.convert('RGB'))
        return image, target


def get_loaders(args):
    ds_root = download_tiny_imagenet(Path(args.data_dir), allow_download=not args.no_download)
    train_tf = transforms.Compose([
        transforms.RandomCrop(64, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    train_ds = datasets.ImageFolder(ds_root / 'train', train_tf)
    val_ds = TinyImageNetVal(ds_root / 'val', train_ds.class_to_idx, val_tf)
    train = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                       drop_last=True, persistent_workers=args.workers > 0)
    val = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                     num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                     persistent_workers=args.workers > 0)
    if len(train_ds) < args.batch_size:
        raise ValueError(f'Batch size {args.batch_size} exceeds dataset size {len(train_ds)}')
    print(f'Tiny ImageNet train={len(train_ds)}, val={len(val_ds)}, '
          f'classes={len(train_ds.classes)}, image_size=64', flush=True)
    return train, val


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


# Muon for internal convolution weights. This is deliberately self-contained:
# torch.optim.Muon on many PyTorch versions accepts only 2D parameters and the
# convolution weights here are 4D. We orthogonalize each flattened Conv2d
# gradient [out_channels, in_channels * kernel_height * kernel_width].
@torch.no_grad()
def muon_newton_schulz(update, ns_steps=5):
    """Approximate the polar factor of a matrix via quintic Newton-Schulz.

    Follows Muon's standard (3.4445, -4.7750, 2.0315) polynomial, which does
    not produce exactly unit singular values. Uses bf16 on supported CUDA GPUs
    and float32 on CPU/unsupported devices.
    """
    if update.ndim != 2:
        raise ValueError('Muon requires a 2D view of each weight tensor')
    x = update.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    # Clamp instead of norm.item(): avoid a device synchronization per matrix.
    # Exactly zero gradients remain zero throughout the iteration.
    norm = torch.linalg.vector_norm(x)
    x = x / norm.clamp_min(1e-7)
    if x.is_cuda and torch.cuda.is_bf16_supported():
        x = x.to(torch.bfloat16)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(ns_steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    if transposed:
        x = x.T
    return x.float()


class ConvMuon(torch.optim.Optimizer):
    """Muon/Nesterov on 2D/4D hidden weights, with RMS-matching update scaling.

    The 0.2 * sqrt(max(m,n)) factor is the 'match_rms_adamw' scaling:
    a Muon learning rate of ~1e-3 produces per-element update RMS ~2e-4
    for an approximately orthogonalized matrix, roughly matching Adam at 2e-4.
    This is a scale heuristic, not an equivalence between the optimizers.
    """
    def __init__(self, params, lr=1e-3, momentum=0.95, ns_steps=5,
                 weight_decay=0.0):
        if lr <= 0 or not (0 <= momentum < 1) or ns_steps < 1:
            raise ValueError('Invalid Muon learning rate, momentum, or NS steps')
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                      ns_steps=ns_steps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.ndim not in (2, 4):
                    raise ValueError(f'Muon got shape {tuple(p.shape)}: expected 2D or 4D')
                grad = p.grad.detach()
                if grad.is_sparse:
                    raise ValueError('Muon does not support sparse gradients')
                grad_f32 = grad.float()
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p, dtype=torch.float32)
                buffer = state['momentum_buffer']
                buffer.mul_(momentum).add_(grad_f32)
                nesterov_grad = grad_f32 + momentum * buffer
                matrix = nesterov_grad.reshape(nesterov_grad.shape[0], -1)
                rows, cols = matrix.shape
                ortho = muon_newton_schulz(matrix, group['ns_steps'])
                # Weight decay is decoupled and applies to critic Muon weights.
                if group['weight_decay']:
                    p.mul_(1.0 - lr * group['weight_decay'])
                p.add_(ortho.reshape_as(p).to(p.dtype),
                       alpha=-lr * 0.2 * math.sqrt(max(rows, cols)))
        return loss


def select_muon_parameters(model, role):
    """Return an explicit, auditable split of Muon vs Adam parameter names.

    Generator: fc (latent input) and to_rgb (RGB output) -> Adam;
               every block convolution (main and skip paths) -> Muon.
    Discriminator: RGB-facing first conv and skip projection -> Adam;
                   all later internal convolutions -> Muon;
                   trunk_mlp, to_features projector, to_logit head -> AdamW.
    Norm scales/offsets and all biases -> Adam in either model.
    """
    if role not in ('g', 'd'):
        raise ValueError('role must be g or d')
    muon, adam = [], []
    selected = set()
    named_modules = dict(model.named_modules())
    for name, p in model.named_parameters():
        module_name, _, leaf = name.rpartition('.')
        module = named_modules[module_name] if module_name else model
        is_hidden_conv = isinstance(module, nn.Conv2d) and leaf == 'weight'
        if role == 'g':
            # Only G.blocks.* Conv2d weight matrices are Muonized.
            use_muon = is_hidden_conv and name.startswith('blocks.')
        else:
            # D.blocks.0.conv1 and D.blocks.0.skip touch RGB input.
            is_rgb_input = name in ('blocks.0.conv1.weight',
                                    'blocks.0.skip.weight')
            use_muon = (is_hidden_conv and name.startswith('blocks.')
                        and not is_rgb_input)
        (muon if use_muon else adam).append((name, p))
        if id(p) in selected:
            raise RuntimeError(f'Duplicate parameter in optimizer selection: {name}')
        selected.add(id(p))
    assert len(selected) == len(list(model.parameters()))
    assert muon, f'No hidden convolutions selected for {role}'
    return muon, adam


def critic_adamw_groups(named_params, weight_decay):
    """Decoupled critic decay only on matrix/conv weights; never on norm/bias."""
    decay, no_decay = [], []
    for name, param in named_params:
        (decay if name.endswith('.weight') and param.ndim >= 2 else no_decay).append(param)
    groups = []
    if decay:
        groups.append({'params': decay, 'weight_decay': weight_decay})
    if no_decay:
        groups.append({'params': no_decay, 'weight_decay': 0.0})
    return groups


class ModelOptimizer:
    """Explicit Muon/Adam(W) partition; D decays both Muon and AdamW weights."""
    def __init__(self, model, role, args):
        self.mode = args.optimizer
        self.role = role
        adam_lr = args.lr_g if role == 'g' else args.lr_d
        muon_lr = args.muon_lr_g if role == 'g' else args.muon_lr_d
        if self.mode == 'muon':
            muon_pairs, adam_pairs = select_muon_parameters(model, role)
            decay = args.d_weight_decay if role == 'd' else args.muon_weight_decay
            self.muon = ConvMuon([p for _, p in muon_pairs], lr=muon_lr,
                                 momentum=args.muon_momentum, ns_steps=args.muon_ns_steps,
                                 weight_decay=decay)
            self.muon_names = [n for n, _ in muon_pairs]
        else:
            self.muon = None
            adam_pairs = list(model.named_parameters())
            self.muon_names = []
        self.adam_names = [n for n, _ in adam_pairs]
        if role == 'd':
            self.adam = torch.optim.AdamW(
                critic_adamw_groups(adam_pairs, args.d_weight_decay),
                lr=adam_lr, betas=(0.0, 0.9),
            )
        else:
            self.adam = torch.optim.Adam([p for _, p in adam_pairs], lr=adam_lr,
                                         betas=(0.0, 0.9))
        num_muon = sum(p.numel() for g in self.muon.param_groups for p in g['params']) if self.muon else 0
        num_adam = sum(p.numel() for g in self.adam.param_groups for p in g['params'])
        assert num_muon + num_adam == sum(p.numel() for p in model.parameters())
        print(f'{role.upper()} optimizer={self.mode}: Muon {len(self.muon_names)} tensors '
              f'({num_muon:,} params), Adam{("W" if role == "d" else "")} '
              f'{len(self.adam_names)} tensors ({num_adam:,} params)', flush=True)
        if self.muon:
            print(f'  {role.upper()} Muon weights: {", ".join(self.muon_names)}', flush=True)
        if role == 'd':
            print(f'  D decoupled weight decay={args.d_weight_decay} (matrix/conv weights only; biases/norms exempt)', flush=True)

    def zero_grad(self, set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        if self.muon:
            self.muon.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.adam.step()
        if self.muon:
            self.muon.step()

    def state_dict(self):
        return dict(format='tiny_split_muon_adamw_v2', mode=self.mode,
                    adam=self.adam.state_dict(),
                    muon=self.muon.state_dict() if self.muon else None,
                    muon_names=self.muon_names, adam_names=self.adam_names)

    def load_state_dict(self, state):
        if state.get('format') != 'tiny_split_muon_adamw_v2':
            raise ValueError('Old optimizer state is incompatible with Tiny ImageNet MLP/weight-decay setup.')
        if state['mode'] != self.mode:
            raise ValueError('Optimizer mode changed; cannot safely resume.')
        if state['muon_names'] != self.muon_names or state['adam_names'] != self.adam_names:
            raise ValueError('Optimizer parameter partition changed; cannot safely resume.')
        self.adam.load_state_dict(state['adam'])
        if self.muon:
            self.muon.load_state_dict(state['muon'])


def wgan_gradient_penalty(critic, real, fake):
    """Per-example WGAN-GP on straight-line interpolations, in full float32.

    create_graph=True ensures gradients of the penalty reach critic weights.
    Caller supplies detached fake images. The critic must have no BatchNorm.
    """
    if real.shape != fake.shape:
        raise ValueError('Real/fake batches must have identical shapes for WGAN-GP')
    batch = real.size(0)
    with torch.autocast(device_type=real.device.type, enabled=False):
        alpha = torch.rand((batch, 1, 1, 1), device=real.device, dtype=torch.float32)
        interpolated = (alpha * real.float() + (1.0 - alpha) * fake.float()).requires_grad_(True)
        critic_scores, _ = critic(interpolated)
        gradients = torch.autograd.grad(
            outputs=critic_scores.float().sum(),
            inputs=interpolated,
            create_graph=True,
            only_inputs=True,
        )[0]
        gradient_norm = gradients.reshape(batch, -1).norm(2, dim=1)
        penalty = ((gradient_norm - 1.0) ** 2).mean()
    return penalty, gradient_norm.detach().mean()


def make_models(args, device):
    G = Generator(args.z_dim, args.channels).to(device)
    D = Discriminator(args.channels, args.feat_dim, args.head_negative_slope).to(device)
    return G, D


@torch.no_grad()
def update_ema(ema, model, decay):
    for ep, p in zip(ema.parameters(), model.parameters()):
        ep.lerp_(p, 1.0 - decay)
    for eb, b in zip(ema.buffers(), model.buffers()):
        eb.copy_(b)


@torch.no_grad()
def save_grid(model, z, path: Path, nrow=8):
    was_training = model.training
    model.eval()
    images = model(z).float().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    utils.save_image(images, path, nrow=nrow, normalize=True, value_range=(-1, 1))
    model.train(was_training)


def next_batch(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def save_checkpoint(path, G, D, G_ema, opt_g, opt_d, sigreg, args, step):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(dict(step=step, args=vars(args), G=G.state_dict(), D=D.state_dict(),
                    G_ema=G_ema.state_dict(), opt_g=opt_g.state_dict(),
                    opt_d=opt_d.state_dict(),
                    sigreg_rng_state=sigreg.projection_rng.get_state()), tmp)
    os.replace(tmp, path)


def make_fid_metric(device):
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        return FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    except Exception as exc:
        raise RuntimeError('FID needs: pip install torchmetrics torch-fidelity. '
                           'Inception weights also need downloading on first use.') from exc


def to_uint8(images):
    return ((images.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)


@torch.no_grad()
def evaluate_fid(G_ema, val_loader, args, device):
    metric = make_fid_metric(device)
    n = 0
    for real, _ in val_loader:
        if n >= args.fid_images:
            break
        real = real.to(device, non_blocking=True)
        real = real[:args.fid_images - n]
        metric.update(to_uint8(real), real=True)
        n += real.size(0)
    n = 0
    G_ema.eval()
    while n < args.fid_images:
        batch = min(args.batch_size, args.fid_images - n)
        z = torch.randn(batch, args.z_dim, device=device)
        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=bf16_amp_enabled(device, args)):
            generated = G_ema(z)
        metric.update(to_uint8(generated), real=False)
        n += batch
    return float(metric.compute().item())




def append_log(file, row):
    is_new = not file.exists()
    with file.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def configure_storage(args):
    """Place output artifacts on a mounted Colab Google Drive when requested.

    Dataset remains in local /content/data for fast input reads. Mounting is
    performed from the Colab notebook, not automatically from a subprocess.
    """
    if not args.save_to_drive:
        return
    mount = Path('/content/drive')
    if not (mount / 'MyDrive').is_dir() or not os.path.ismount(str(mount)):
        raise RuntimeError(
            'Google Drive is not mounted. In a Colab cell run:\n'
            "  from google.colab import drive\n  drive.mount('/content/drive')\n"
            'Then rerun with --save-to-drive. Refusing to silently write to local /content/drive.'
        )
    subdir = Path(args.drive_subdir)
    if subdir.is_absolute() or '..' in subdir.parts or not subdir.parts:
        raise ValueError('--drive-subdir must be a relative folder within MyDrive')
    drive_outdir = mount / 'MyDrive' / subdir
    if args.mode == 'train':
        args.outdir = str(drive_outdir)
    else:
        if args.sample_outdir == './generated':
            args.sample_outdir = str(drive_outdir / 'generated')
    print(f'Google Drive output enabled: {drive_outdir}', flush=True)


def train(args):
    if args.image_size != 64:
        raise ValueError('This architecture generates 64x64 images')
    if args.gp_lambda <= 0 or args.d_steps < 1:
        raise ValueError('GP coefficient must be positive and d_steps >= 1')
    if args.d_weight_decay < 0 or args.drift_epsilon < 0:
        raise ValueError('Weight decay and critic drift cannot be negative')
    if args.lambda_d < 0 or args.lambda_g < 0:
        raise ValueError('SIGReg coefficients cannot be negative')
    if args.sigreg_reference_batch < 0:
        raise ValueError('Reference batch cannot be negative')
    if not (0 <= args.head_negative_slope < 1):
        raise ValueError('--head-negative-slope must be in [0, 1)')
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda' and args.amp and not torch.cuda.is_bf16_supported():
        print('BF16 not supported on this GPU; using FP32.')
    run_dir = Path(args.outdir) / f'{args.arm}_tiny_wgangp_diag_affine_{args.optimizer}_seed{args.seed}'
    run_dir.mkdir(parents=True, exist_ok=True)
    args.gan_objective = 'tiny-imagenet-wgangp-diagonal-affine-leakyrelu-v1'
    if args.auto_resume and not args.resume and (run_dir / 'latest.pt').exists():
        args.resume = str(run_dir / 'latest.pt')
        print(f'Auto-resume: {args.resume}', flush=True)
    if args.resume and args.init_from:
        raise ValueError('Use --resume or --init-from, not both')
    (run_dir / 'config.json').write_text(json.dumps(vars(args), indent=2))
    script_path = Path(__file__).resolve()
    if script_path.is_file() and script_path != (run_dir / 'training_script.py').resolve():
        shutil.copyfile(script_path, run_dir / 'training_script.py')
    train_loader, val_loader = get_loaders(args)
    iterator = iter(train_loader)
    G, D = make_models(args, device)
    G_ema = copy.deepcopy(G).eval()
    for param in G_ema.parameters():
        param.requires_grad_(False)
    sigreg = SIGReg(args.slices, args.knots, args.t_max).to(device)
    sigreg.initialize_rng(device, args.seed + 1000003)
    opt_g = ModelOptimizer(G, 'g', args)
    opt_d = ModelOptimizer(D, 'd', args)
    start = 0
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        # Only model *generator* weights can be safely reused from legacy runs.
        # Critic architecture changed by adding gamma/beta and the nonlinearity.
        G.load_state_dict(ckpt['G'])
        G_ema.load_state_dict(ckpt.get('G_ema', ckpt['G']))
        print('Initialized generator ONLY from old checkpoint; critic/optimizers start fresh.', flush=True)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        prev = ckpt.get('args', {})
        if prev.get('gan_objective') != args.gan_objective:
            raise ValueError('Cannot resume: critic architecture differs from this experiment')
        if prev.get('arm') != args.arm:
            raise ValueError('Cannot resume: SIGReg arm differs from checkpoint')
        for key in ('optimizer','channels','z_dim','feat_dim','head_negative_slope',
                    'lambda_d','lambda_g','sigreg_reference_batch'):
            if prev.get(key) != getattr(args, key):
                raise ValueError(f'Cannot resume with changed {key}: {prev.get(key)} vs {getattr(args, key)}')
        G.load_state_dict(ckpt['G'])
        D.load_state_dict(ckpt['D'])
        G_ema.load_state_dict(ckpt['G_ema'])
        opt_g.load_state_dict(ckpt['opt_g'])
        opt_d.load_state_dict(ckpt['opt_d'])
        if 'sigreg_rng_state' in ckpt:
            sigreg.projection_rng.set_state(ckpt['sigreg_rng_state'])
        start = int(ckpt['step'])
        print(f'Resuming from step {start}', flush=True)
    fixed_rng = torch.Generator(device='cpu').manual_seed(args.seed + 10000)
    fixed_z = torch.randn(64, args.z_dim, generator=fixed_rng).to(device)
    use_sig = args.arm == 'sigreg'
    print(f'Run={run_dir} device={device} arm={args.arm} '
          f'head=diag_affine_LeakyReLU(slope={args.head_negative_slope}) '
          f'WGAN-GP={args.gp_lambda} Muon={args.optimizer == "muon"} '
          f'D/G-SIGReg={use_sig} moment_penalties=False '
          f'critic_decay={args.d_weight_decay} drift={args.drift_epsilon}', flush=True)
    t0 = time.perf_counter()
    log_path = run_dir / 'metrics.csv'
    for step in range(start + 1, args.steps + 1):
        D.train()
        # Never update generator BatchNorm running statistics on D-only steps.
        G.eval()
        for p in D.parameters():
            p.requires_grad_(True)
        for _ in range(args.d_steps):
            (real, _), iterator = next_batch(iterator, train_loader)
            real = real.to(device, non_blocking=True)
            batch = real.size(0)
            with torch.no_grad():
                with torch.autocast('cuda', dtype=torch.bfloat16,
                                    enabled=bf16_amp_enabled(device, args)):
                    fake = G(torch.randn(batch, args.z_dim, device=device))
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16,
                                enabled=bf16_amp_enabled(device, args)):
                logits, h = D(torch.cat([real, fake], dim=0))
                real_logits, fake_logits = logits.split(batch, dim=0)
                real_features = h[:batch]
                d_adv = fake_logits.float().mean() - real_logits.float().mean()
            # Exact same interpolated-image gradient penalty for both arms.
            gp_real, gp_fake = real, fake
            if args.gp_batch_size and batch > args.gp_batch_size:
                indices = torch.randperm(batch, device=device)[:args.gp_batch_size]
                gp_real, gp_fake = real[indices], fake[indices]
            gp, gp_grad_norm = wgan_gradient_penalty(D, gp_real, gp_fake)
            if use_sig:
                d_sig_raw = sigreg(real_features)
                d_sig = d_sig_raw * (args.sigreg_reference_batch / batch if args.sigreg_reference_batch else 1.0)
            else:
                d_sig_raw = real_logits.new_zeros(())
                d_sig = real_logits.new_zeros(())
            drift = (real_logits.float().mean().square() if args.drift_mode == 'mean'
                     else real_logits.float().square().mean())
            d_loss = d_adv + args.gp_lambda * gp + args.lambda_d * d_sig + args.drift_epsilon * drift
            d_loss.backward()
            opt_d.step()

        # Freeze critic parameters, not input gradients to G.
        G.train()
        D.eval()
        for p in D.parameters():
            p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=bf16_amp_enabled(device, args)):
            generated = G(torch.randn(args.batch_size, args.z_dim, device=device))
            g_logits, g_features = D(generated)
            g_adv = -g_logits.float().mean()
        if use_sig:
            g_sig_raw = sigreg(g_features)
            g_sig = g_sig_raw * (args.sigreg_reference_batch / generated.size(0) if args.sigreg_reference_batch else 1.0)
        else:
            g_sig_raw = g_logits.new_zeros(())
            g_sig = g_logits.new_zeros(())
        g_loss = g_adv + args.lambda_g * g_sig
        g_loss.backward()
        opt_g.step()
        update_ema(G_ema, G, args.ema)

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - t0
            with torch.no_grad():
                # For the vanilla arm: monitor, but DO NOT optimize, full-space SIGReg.
                # Dedicated RNG means these measurements cannot perturb GAN noise.
                if use_sig:
                    d_monitor = d_sig_raw.detach()
                    g_monitor = g_sig_raw.detach()
                else:
                    d_monitor = sigreg(real_features.detach())
                    g_monitor = sigreg(g_features.detach())
                h_real = real_features.float()
                h_fake = g_features.float()
                gamma = D.gamma.detach().float()
                beta = D.beta.detach().float()
            record = dict(
                step=step, elapsed_seconds=round(elapsed, 1), arm=args.arm,
                d_adv=float(d_adv.detach()), d_gp=float(gp.detach()),
                gp_grad_norm=float(gp_grad_norm),
                d_total=float(d_loss.detach()),
                g_adv=float(g_adv.detach()), g_total=float(g_loss.detach()),
                d_sig_weighted=float((args.lambda_d * d_sig).detach()), d_sig_probe=float(d_monitor),
                g_sig_weighted=float((args.lambda_g * g_sig).detach()), g_sig_probe=float(g_monitor),
                d_drift=float(drift.detach()),
                d_feature_mean_norm=float(h_real.mean(0).norm()),
                d_feature_rms=float(h_real.square().mean().sqrt()),
                g_feature_rms=float(h_fake.square().mean().sqrt()),
                gamma_mean=float(gamma.mean()), gamma_rms=float(gamma.square().mean().sqrt()),
                gamma_max_abs=float(gamma.abs().max()),
                beta_rms=float(beta.square().mean().sqrt()),
                d_head_norm=float(D.to_logit.weight.float().norm().detach()),
                d_real_score=float(real_logits.float().mean().detach()),
                d_fake_score=float(fake_logits.float().mean().detach()),
                wasserstein_est=float((real_logits.float().mean() - fake_logits.float().mean()).detach()),
            )
            append_log(log_path, record)
            print(' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                           for k, v in record.items()), flush=True)
        if step == 1 or step % args.sample_every == 0 or step == args.steps:
            save_grid(G_ema, fixed_z, run_dir / 'samples' / f'step_{step:07d}.png')
        if args.fid_every and (step % args.fid_every == 0 or step == args.steps):
            fid = evaluate_fid(G_ema, val_loader, args, device)
            with (run_dir / 'fid.csv').open('a') as f:
                f.write(f'{step},{fid}\n')
            print(f'FID step={step}: {fid:.3f} using {args.fid_images} real/fake images', flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(run_dir / 'latest.pt', G, D, G_ema, opt_g, opt_d, sigreg, args, step)
    print(f'Done: {run_dir}', flush=True)

def sample(args):
    if not args.checkpoint:
        raise ValueError('Sampling requires --checkpoint path/to/latest.pt')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved = ckpt['args']
    model = Generator(saved['z_dim'], saved['channels']).to(device)
    model.load_state_dict(ckpt['G_ema'])
    model.eval()
    seed_everything(args.seed)
    out = Path(args.sample_outdir)
    out.mkdir(parents=True, exist_ok=True)
    for start in range(0, args.num_samples, args.batch_size):
        bs = min(args.batch_size, args.num_samples - start)
        with torch.no_grad():
            z = torch.randn(bs, saved['z_dim'], device=device)
            images = model(z).float().cpu()
        for offset, img in enumerate(images):
            utils.save_image(img, out / f'{start + offset:05d}.png', normalize=True,
                             value_range=(-1, 1))
    print(f'Saved {args.num_samples} images to {out}', flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--mode', choices=('train', 'sample'), default='train')
    p.add_argument('--arm', choices=ARMS, default='sigreg',
                   help='sigreg: real+fake full SIGReg; vanilla: no SIGReg, same architecture')
    p.add_argument('--data-dir', default='./data')
    p.add_argument('--outdir', default='./runs', help='Output base directory (ignored with --save-to-drive)')
    p.add_argument('--save-to-drive', action='store_true',
                   help='Save checkpoints, metrics, sample grids and FID directly to mounted Colab Google Drive')
    p.add_argument('--drive-subdir', default='GAN_Experiments/TinyImageNet_DiagAffine_WGAN',
                   help='Relative folder under Google Drive/MyDrive used with --save-to-drive')
    p.add_argument('--auto-resume', action='store_true',
                   help='Continue from latest.pt in the output run directory when available')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--no-download', action='store_true', help='Require existing extracted dataset or ZIP')
    p.add_argument('--image-size', type=int, default=64)
    p.add_argument('--z-dim', type=int, default=128)
    p.add_argument('--feat-dim', type=int, default=128)
    p.add_argument('--channels', type=int, default=128)
    p.add_argument('--lr-d', type=float, default=2e-4)
    p.add_argument('--optimizer', choices=('adam', 'muon'), default='muon',
                   help='Muon on internal conv weights, Adam on excluded weights. Adam keeps old baseline.')
    p.add_argument('--muon-lr-g', type=float, default=1e-3,
                   help='Muon LR for G hidden convs; match_rms_adamw update scale')
    p.add_argument('--muon-lr-d', type=float, default=1e-3,
                   help='Muon LR for D hidden convs; match_rms_adamw update scale')
    p.add_argument('--muon-momentum', type=float, default=0.95)
    p.add_argument('--muon-ns-steps', type=int, default=5)
    p.add_argument('--muon-weight-decay', type=float, default=0.0, help='Generator Muon weight decay only')
    p.add_argument('--d-weight-decay', type=float, default=0.01,
                   help='Critic decoupled weight decay on Muon and AdamW matrix/conv weights (not biases/norms)')
    p.add_argument('--drift-epsilon', type=float, default=0.0,
                   help='Optional critic score-origin penalty; 0 disables it')
    p.add_argument('--drift-mode', choices=('mean', 'squared'), default='mean',
                   help='mean: square of mean real score (only anchors origin); squared: mean score squared')
    p.add_argument('--lr-g', type=float, default=2e-4)
    p.add_argument('--d-steps', type=int, default=5, help='Critic updates per generator update')
    p.add_argument('--gp-lambda', type=float, default=10.0, help='WGAN-GP interpolation gradient penalty coefficient')
    p.add_argument('--gp-batch-size', type=int, default=0,
                   help='Use this many real/fake pairs for GP per critic update; 0=full batch')
    p.add_argument('--lambda-d', type=float, default=0.02)
    p.add_argument('--lambda-g', type=float, default=0.02)
    p.add_argument('--head-negative-slope', type=float, default=0.1,
                   help='LeakyReLU negative slope after diagonal affine; 0 gives ordinary ReLU')
    p.add_argument('--sigreg-reference-batch', type=int, default=64,
                   help='Multiply raw SIGReg B-statistic by this/B; 0 disables scaling (old behavior)')
    p.add_argument('--slices', type=int, default=256)
    p.add_argument('--knots', type=int, default=17)
    p.add_argument('--t-max', type=float, default=3.0)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--sample-every', type=int, default=1000)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--fid-every', type=int, default=0, help='0 disables costly optional FID eval')
    p.add_argument('--fid-images', type=int, default=2000)
    p.add_argument('--resume', default='', help='Resume a checkpoint from this diagonal-affine experiment only')
    p.add_argument('--init-from', default='', help='Initialize ONLY generator and EMA from an old checkpoint; critic remains fresh')
    p.add_argument('--checkpoint', default='')
    p.add_argument('--num-samples', type=int, default=64)
    p.add_argument('--sample-outdir', default='./generated')
    return p.parse_args()


if __name__ == '__main__':
    arguments = parse_args()
    configure_storage(arguments)
    if arguments.mode == 'train':
        train(arguments)
    else:
        sample(arguments)

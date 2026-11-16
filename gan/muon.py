import math
import torch
from torch import nn
from torch.nn import functional as F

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


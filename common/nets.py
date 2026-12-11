import numpy as np
import torch
from torch import nn


def mlp(sizes, activation=nn.ReLU, gains=None):
    """Linear layers with uniform init in +-gain/sqrt(inputs) and zero bias."""
    layers = []
    for i, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        linear = nn.Linear(n_in, n_out)
        bound = (gains[i] if gains else 3**0.5) / n_in**0.5
        nn.init.uniform_(linear.weight, -bound, bound)
        nn.init.zeros_(linear.bias)
        layers += [linear, activation()]
    return nn.Sequential(*layers[:-1])


def _linears(net):
    return [m for m in net if isinstance(m, nn.Linear)]


def to_flat(net, transposed):
    """Weights in the order the browser reads them.

    transposed[i] is True when layer i is stored as [inputs][outputs].
    """
    parts = []
    for linear, t in zip(_linears(net), transposed):
        w = linear.weight.detach()
        parts += [(w.T if t else w).reshape(-1), linear.bias.detach()]
    return torch.cat(parts).numpy().astype(np.float32)


def from_flat(net, flat, transposed):
    flat, i = torch.from_numpy(np.array(flat)), 0
    with torch.no_grad():
        for linear, t in zip(_linears(net), transposed):
            n_out, n_in = linear.weight.shape
            w = flat[i : i + n_in * n_out]
            linear.weight.copy_(w.view(n_in, n_out).T if t else w.view(n_out, n_in))
            i += n_in * n_out
            linear.bias.copy_(flat[i : i + n_out])
            i += n_out

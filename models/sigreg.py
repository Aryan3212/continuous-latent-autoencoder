from __future__ import annotations

import torch
import torch.nn as nn

from schema import SIGRegCfg


class EppsPulley(nn.Module):
    """Algorithm 1 univariate test, paper-faithful (symmetric grid)."""

    def __init__(self, t_max: float = 5.0, n_points: int = 17):
        super().__init__()
        if n_points % 2 != 1:
            raise ValueError("n_points must be odd")
        t = torch.linspace(-t_max, t_max, n_points, dtype=torch.float32)
        dt = (2 * t_max) / (n_points - 1)
        weights = torch.full((n_points,), dt, dtype=torch.float32)
        weights[0] = dt / 2
        weights[-1] = dt / 2
        phi = torch.exp(-t.square() * 0.5)
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., N, M)
        n_global = x.size(-2)
        x_t = x.unsqueeze(-1) * self.t
        cos_mean = torch.cos(x_t).mean(-3)
        sin_mean = torch.sin(x_t).mean(-3)
        err = (cos_mean - self.phi).square() + sin_mean.square()
        return (err @ self.weights) * n_global


class SlicingUnivariateTest(nn.Module):
    """Algorithm 1 slicing wrapper. Seeded by the training step for
    resume-reproducibility (no hidden internal counter)."""

    def __init__(
        self,
        univariate_test: nn.Module,
        num_slices: int = 256,
        shuffled_marginal: bool = False,
        group_size: int = 80,
    ):
        super().__init__()
        self.univariate_test = univariate_test
        self.num_slices = num_slices
        self.shuffled_marginal = bool(shuffled_marginal)
        self.group_size = int(group_size)
        self._generator: torch.Generator | None = None
        self._generator_device: torch.device | None = None

    def _get_generator(self, device: torch.device, seed: int) -> torch.Generator:
        if self._generator is None or self._generator_device != device:
            self._generator = torch.Generator(device=device)
            self._generator_device = device
        self._generator.manual_seed(seed)
        return self._generator

    def forward(self, x: torch.Tensor, step: int) -> torch.Tensor:
        # x: (N, D)
        autocast_dev = x.device.type if x.device.type in ("cuda", "xla", "cpu") else "cpu"
        with torch.autocast(device_type=autocast_dev, enabled=False):
            x32 = x.float()
            with torch.no_grad():
                if x32.device.type == "xla":
                    cpu_dev = torch.device("cpu")
                    gen = self._get_generator(cpu_dev, int(step))
                    A = torch.randn(x32.size(-1), self.num_slices, device=cpu_dev, dtype=torch.float32, generator=gen)
                    A /= A.norm(p=2, dim=0)
                    A = A.to(device=x32.device, dtype=torch.float32)
                else:
                    gen = self._get_generator(x32.device, int(step))
                    A = torch.randn(x32.size(-1), self.num_slices, device=x32.device, dtype=torch.float32, generator=gen)
                    A /= A.norm(p=2, dim=0)

            sliced = x32 @ A  # (N, M)
            if self.shuffled_marginal and sliced.size(0) >= self.group_size:
                n_groups = sliced.size(0) // self.group_size
                n_use = n_groups * self.group_size
                if x32.device.type == "xla":
                    perm = torch.randperm(sliced.size(0), device=cpu_dev, generator=gen)[:n_use].to(sliced.device)
                else:
                    perm = torch.randperm(sliced.size(0), device=sliced.device, generator=gen)[:n_use]
                grouped = sliced[perm].view(n_groups, self.group_size, self.num_slices)
                stats = self.univariate_test(grouped)  # (n_groups, M)
                return stats.mean()
            stats = self.univariate_test(sliced)  # (M,)
            return stats.mean()


class SIGReg(nn.Module):
    """Paper-faithful SIGReg (Algorithm 1). Input: (N, D). Output: scalar."""

    def __init__(self, cfg: SIGRegCfg):
        super().__init__()
        univariate = EppsPulley(t_max=cfg.t_max, n_points=cfg.n_points)
        self.test = SlicingUnivariateTest(
            univariate_test=univariate,
            num_slices=cfg.num_slices,
            shuffled_marginal=cfg.shuffled_marginal,
            group_size=cfg.group_size,
        )

    def forward(self, z: torch.Tensor, step: int) -> torch.Tensor:
        return self.test(z, step=step)

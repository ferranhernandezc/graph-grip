import torch
from torch import Tensor

NORMAL_DISTRIBUTION = torch.distributions.Normal(loc=0.0, scale=1.0)
CAUCHY_DISTRIBUTION = torch.distributions.Cauchy(loc=0.0, scale=1.0)
GUMBEL_DISTRIBUTION = torch.distributions.Gumbel(loc=0.0, scale=1.0)
POISSON_DISTRIBUTION = torch.distributions.Poisson(rate=1.0)


def f_normal(values: Tensor) -> Tensor:
    if values.numel() == 0:
        return torch.tensor(0.0, device=values.device)
    return torch.sum(values) / torch.sqrt(torch.tensor(values.shape[0], dtype=torch.float32))

def f_cauchy(values: Tensor, norm_cut: float = 5) -> Tensor:
    if values.numel() == 0:
        return torch.tensor(0.0, device=values.device)
    avg_value = torch.mean(values)
    return torch.sign(avg_value) * torch.min(torch.abs(avg_value), torch.tensor(norm_cut))

def f_gumbel(values: Tensor) -> Tensor:
    if values.numel() == 0:
        return torch.tensor(0.0, device=values.device)
    return torch.max(values) - GUMBEL_DISTRIBUTION.scale * torch.log(torch.tensor(values.shape[0], dtype=torch.float32))

def f_poisson(values: Tensor) -> Tensor:
    if values.numel() == 0:
        return torch.tensor(0.0, device=values.device)
    return torch.sum(values) - torch.tensor(values.shape[0], dtype=torch.float32) * POISSON_DISTRIBUTION.rate

TRIP_DISTRIBUTIONS: dict[str, tuple] = {
    "normal": (NORMAL_DISTRIBUTION, f_normal),
    "cauchy": (CAUCHY_DISTRIBUTION, f_cauchy),
    "gumbel": (GUMBEL_DISTRIBUTION, f_gumbel),
    "poisson": (POISSON_DISTRIBUTION, f_poisson),
}

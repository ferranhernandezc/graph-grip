import torch
from torch.distributions.distribution import Distribution


def sample_features(n_nodes: int,
                        d_x: int,
                        samplers: list[Distribution] | Distribution,
                        ) -> torch.Tensor:

    samplers_per_x_dimension = samplers if isinstance(samplers, list) else [samplers for _ in range(d_x)]

    assert len(samplers_per_x_dimension) == d_x, "The number of samplers must match the number of feature dimensions (d_x)"

    x = torch.zeros((n_nodes, d_x), device=samplers_per_x_dimension[0].sample(sample_shape=(1,)).device)

    for j, sampler in enumerate(samplers_per_x_dimension):
        x[:,j] = sampler.sample(sample_shape=(x.shape[0],))

    return x

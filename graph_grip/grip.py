from collections.abc import Callable

import torch
from torch.distributions.distribution import Distribution
from torch.distributions.normal import Normal

from graph_grip.compute_targets import aggregate_ranges_in_dimensions
from graph_grip.sample_features import sample_features

TensorialFunction = Callable[[torch.Tensor], torch.Tensor]

def generate_grip(nodes: list[int],
                  edge_index: torch.Tensor,
                  x_dimensions_to_ranges: list[int] | None = None,
                  y_dimensions_to_ranges: list[int] | None = None,
                  samplers_and_functions: list[tuple[Distribution, TensorialFunction]] | tuple[Distribution, TensorialFunction] | None = None,
                  final_combination: TensorialFunction | None = None,
                  ):

    x_dimensions_to_ranges = x_dimensions_to_ranges or [1]
    y_dimensions_to_ranges = y_dimensions_to_ranges or [1]
    samplers_and_functions = samplers_and_functions or [(Normal(0, 1), normal_aggregation_function)]

    if not isinstance(samplers_and_functions, list):
        samplers_and_functions = [samplers_and_functions for _ in range(len(x_dimensions_to_ranges))]

    assert len(x_dimensions_to_ranges) == len(samplers_and_functions), "The length of x_dimensions_to_ranges and samplers_and_functions must be the same"

    d_x = len(x_dimensions_to_ranges)
    n_nodes = len(nodes)

    x = sample_features(n_nodes, d_x, [sf[0] for sf in samplers_and_functions])

    y_hat = aggregate_ranges_in_dimensions(x=x,
                                           edge_index=edge_index,
                                           aggregation_functions_per_x_dimension=[sf[1] for sf in samplers_and_functions],
                                           x_dimensions_to_ranges=x_dimensions_to_ranges,
                                           y_dimensions_to_ranges=y_dimensions_to_ranges)

    y = final_combination(y_hat) if final_combination else y_hat

    return x, y


def normal_aggregation_function(x: torch.Tensor) -> torch.Tensor:
    """Example of an aggregation function that normalizes the sum of the features."""
    agg = x.sum(dim=0)
    n = x.shape[0]
    if n == 0:
        # For empty input, return the (zero) sum with the correct shape, device, and dtype.
        return agg
    return agg / (n ** 0.5)

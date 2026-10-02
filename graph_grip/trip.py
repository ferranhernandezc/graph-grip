import torch
from torch.distributions.distribution import Distribution

from graph_grip.grip import TensorialFunction, generate_grip


def generate_trip(nodes: list[int],
                  edge_index: torch.Tensor,
                  k_range: int,
                  sampler_and_function: tuple[Distribution, TensorialFunction] | None = None,
                  final_combination: TensorialFunction | None = None,
                  ) -> tuple[torch.Tensor, torch.Tensor]:

    return generate_grip(nodes,
                         edge_index,
                         x_dimensions_to_ranges=[k_range],
                         y_dimensions_to_ranges=[k_range],
                         samplers_and_functions=sampler_and_function,
                         final_combination=final_combination)

from collections.abc import Callable

import torch


def aggregate_ranges_in_dimensions(x: torch.Tensor,
                    edge_index: torch.Tensor,
                    aggregation_functions_per_x_dimension: list[Callable[[torch.Tensor], torch.Tensor]],
                    x_dimensions_to_ranges: list[int],
                    y_dimensions_to_ranges: list[int],
                    ) -> torch.Tensor:

    d_y_hat = len(y_dimensions_to_ranges)

    y_hat = torch.zeros((x.shape[0], d_y_hat), device=x.device)

    for node in range(x.shape[0]):
        y_hat[node,:] = dirac_aggregate_multiple_ranges(node=node,
                                                        x=x,
                                                        edge_index=edge_index,
                                                        aggregation_functions_per_x_dimension=aggregation_functions_per_x_dimension,
                                                        x_dimensions_to_ranges=x_dimensions_to_ranges,
                                                        y_dimensions_to_ranges=y_dimensions_to_ranges)

    return y_hat

def dirac_aggregate_multiple_ranges(node: int,
                                    x: torch.Tensor,
                                    edge_index: torch.Tensor,
                                    aggregation_functions_per_x_dimension: list[Callable[[torch.Tensor], torch.Tensor]],
                                    x_dimensions_to_ranges: list[int],
                                    y_dimensions_to_ranges: list[int]) -> torch.Tensor:

    assert len(x_dimensions_to_ranges) == len(aggregation_functions_per_x_dimension) == x.shape[1], "The length of x_dimensions_to_ranges,  aggregation_functions_per_x_dimension and x.shape[1] must be the same"


    nodes_at_ranges = nodes_at_distances_k(node=node, ranges=y_dimensions_to_ranges, edge_index=edge_index, num_nodes=x.shape[0])

    ranges_to_x_dimensions = {j: i for i, j in enumerate(x_dimensions_to_ranges)}

    y = torch.zeros(len(y_dimensions_to_ranges), device=x.device)

    for i, k_range in enumerate(y_dimensions_to_ranges):

        x_dim = ranges_to_x_dimensions[k_range]
        y[i] = aggregation_functions_per_x_dimension[x_dim](x[nodes_at_ranges[k_range], x_dim])

    return y

def nodes_at_distances_k(
    node: int,
    ranges: list[int],
    edge_index: torch.Tensor,
    num_nodes: int,
) -> dict[int, torch.Tensor]:
    r"""Computes the nodes at exactly distance k of the node specified.

    Args:
        node (int): The central seed node.
        num_hops (list[int]): The various distances that must be used.
        edge_index (LongTensor): The edge indices.
        num_nodes (int, optional): The number of nodes, *i.e.*
            :obj:`max_val + 1` of :attr:`edge_index`. (default: :obj:`None`)
        flow (str, optional): The flow direction of :math:`k`-hop aggregation
            (:obj:`"source_to_target"` or :obj:`"target_to_source"`).
            (default: :obj:`"source_to_target"`)

    :rtype: (:class:`LongTensor`, :class:`LongTensor`, :class:`LongTensor`,
             :class:`BoolTensor`)
    """
    col, row = edge_index

    node_mask = row.new_empty(num_nodes, dtype=torch.bool)
    edge_mask = row.new_empty(row.size(0), dtype=torch.bool)

    node_idx = torch.tensor([node], device=row.device, dtype=torch.int)

    subsets = [node_idx]
    superset = torch.cat([node_idx]).unique()
    new_nodes = None

    ranges = sorted(ranges)

    j_range = 0

    nodes_at_ranges = {}

    for curr_range in range(max(ranges)):
        node_mask.fill_(False)
        node_mask[subsets[-1]] = True
        torch.index_select(node_mask, 0, row, out=edge_mask)
        new_nodes = col[edge_mask].unique()

        if ranges[j_range] == curr_range+1:
            exact_nodes = new_nodes[~torch.isin(new_nodes, superset)]
            nodes_at_ranges[ranges[j_range]] = exact_nodes
            j_range += 1

        superset = torch.cat([superset, new_nodes]).unique()
        subsets.append(new_nodes)

    return nodes_at_ranges

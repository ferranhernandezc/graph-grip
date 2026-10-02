import math

import pytest
import torch

from graph_grip.compute_targets import (
    aggregate_ranges_in_dimensions,
    nodes_at_distances_k,
)
from graph_grip.utils import distance_in_donut, donut_graph, get_donut_modulo_number


class TestComputeTargets:
    @pytest.mark.parametrize("width, k_range", [(3, 7), (13, 25)])
    def test_nodes_at_distances_k_modular_graph(self, width, k_range):

        edge_index = donut_graph(width, k_range)

        node = 0
        ranges = list(range(math.ceil(k_range/4), k_range+1, math.ceil(k_range/4)))

        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = edge_index.max()+1

        test_nodes_at_ranges = nodes_at_distances_k(
            node=node,
            ranges=ranges,
            edge_index=edge_index,
            num_nodes=modulo_num*width,
        )

        true_nodes_at_ranges = {k: [] for k in ranges}

        for v in range(num_nodes):
            donut_distance = distance_in_donut(node, v, modulo_num)
            if donut_distance in true_nodes_at_ranges:
                true_nodes_at_ranges[donut_distance].append(v)

        true_nodes_at_ranges = {key: torch.tensor(val) for key, val in true_nodes_at_ranges.items()}


        for k, test_nodes in test_nodes_at_ranges.items():
            print(torch.sort(true_nodes_at_ranges[k])[0])
            print(torch.sort(test_nodes)[0])
            assert (torch.sort(true_nodes_at_ranges[k])[0] == torch.sort(test_nodes)[0]).all(), "The computed nodes at exact distance k failed"

    @pytest.mark.parametrize("width, k_range", [(3, 7), (13, 25)])
    def test_nodes_at_distances_k_seed_not_in_result(self, width, k_range):
        """The seed node should never appear in any of its own distance-k sets."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        node = 0
        ranges = list(range(1, k_range + 1))

        result = nodes_at_distances_k(
            node=node, ranges=ranges,
            edge_index=edge_index, num_nodes=num_nodes,
        )

        for k, nodes in result.items():
            assert node not in nodes.tolist(), \
                f"Seed node {node} found in its own distance-{k} set"

    @pytest.mark.parametrize("width, k_range", [(3, 7), (13, 25)])
    def test_nodes_at_distances_k_disjoint_ranges(self, width, k_range):
        """Nodes at different distances should be disjoint sets."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        node = 0
        ranges = list(range(1, k_range + 1))

        result = nodes_at_distances_k(
            node=node, ranges=ranges,
            edge_index=edge_index, num_nodes=num_nodes,
        )

        all_nodes = []
        for nodes in result.values():
            all_nodes.extend(nodes.tolist())
        assert len(all_nodes) == len(set(all_nodes)), \
            "Distance sets should be disjoint"

    @pytest.mark.parametrize("width, k_range", [(3, 7), (13, 25)])
    def test_nodes_at_distances_k_returns_requested_keys(self, width, k_range):
        """The returned dict should contain exactly the requested range keys."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        ranges = [1, 2, k_range]

        result = nodes_at_distances_k(
            node=0, ranges=ranges,
            edge_index=edge_index, num_nodes=modulo_num * width,
        )

        assert set(result.keys()) == set(ranges)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_nodes_at_distances_k_consistent_across_seeds(self, width, k_range):
        """Nodes in the same donut column should see the same neighbourhood
        sizes at each distance (vertex-transitivity within a column)."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        ranges = [1, 2]

        counts_by_seed = []
        for node in range(width):
            result = nodes_at_distances_k(
                node=node, ranges=ranges,
                edge_index=edge_index, num_nodes=num_nodes,
            )
            counts_by_seed.append({k: len(v) for k, v in result.items()})

        for k in ranges:
            sizes = [c[k] for c in counts_by_seed]
            assert len(set(sizes)) == 1, \
                f"All column-0 nodes should have the same count at distance {k}"

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_nodes_at_distances_k_single_range(self, width, k_range):
        """Requesting a single range should match brute-force donut distances."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        node = 1

        result = nodes_at_distances_k(
            node=node, ranges=[3],
            edge_index=edge_index, num_nodes=num_nodes,
        )

        expected = sorted(
            v for v in range(num_nodes)
            if distance_in_donut(node, v, modulo_num) == 3
        )

        assert sorted(result[3].tolist()) == expected

    @pytest.mark.parametrize("width, k_range", [(13, 25)])
    def test_aggregate_ranges_in_dimensions_donut_graph(self, width, k_range):

        edge_index = donut_graph(width, k_range)

        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = edge_index.max()+1

        x = torch.stack(
            [torch.arange(num_nodes), torch.arange(num_nodes) + 10],
            dim=1,
        ).float()

        y = aggregate_ranges_in_dimensions(
            x=x,
            edge_index=edge_index,
            aggregation_functions_per_x_dimension=[torch.sum, torch.sum],
            x_dimensions_to_ranges=[2, 1],
            y_dimensions_to_ranges=[1, 2],
        )

        ranges_to_x_dimensions = {2: 0, 1: 1}

        true_y = torch.zeros((num_nodes, 2))

        for u in range(num_nodes):
            for j, k in enumerate([1, 2]):

                nodes = []
                for v in range(num_nodes):
                    if distance_in_donut(u, v, modulo_num) == k:
                        nodes.append(v)

                nodes = torch.tensor(nodes)
                true_y[u, j] = torch.sum(x[nodes, ranges_to_x_dimensions[k]])

        assert torch.allclose(y, true_y), \
            "aggregate_ranges_in_dimensions produced incorrect aggregation"

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_aggregate_output_shape(self, width, k_range):
        """Output shape should be (num_nodes, len(y_dimensions_to_ranges))."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        d_x = 3
        x = torch.ones(num_nodes, d_x)

        y = aggregate_ranges_in_dimensions(
            x=x,
            edge_index=edge_index,
            aggregation_functions_per_x_dimension=[torch.sum] * d_x,
            x_dimensions_to_ranges=[1, 2, 3],
            y_dimensions_to_ranges=[1, 2, 3],
        )

        assert y.shape == (num_nodes, 3)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_aggregate_constant_features(self, width, k_range):
        """With constant features, sum aggregation should equal
        (number of neighbours at distance k) * constant."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        c = 5.0
        x = torch.full((num_nodes, 1), c)

        y = aggregate_ranges_in_dimensions(
            x=x,
            edge_index=edge_index,
            aggregation_functions_per_x_dimension=[torch.sum],
            x_dimensions_to_ranges=[1],
            y_dimensions_to_ranges=[1],
        )

        for u in range(num_nodes):
            count = sum(
                1 for v in range(num_nodes)
                if distance_in_donut(u, v, modulo_num) == 1
            )
            assert y[u, 0].item() == pytest.approx(count * c), \
                f"Node {u}: expected {count * c}, got {y[u, 0].item()}"

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_aggregate_mean_aggregation(self, width, k_range):
        """Mean aggregation on the donut graph should match brute-force."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        x = torch.arange(num_nodes).float().unsqueeze(1)

        y = aggregate_ranges_in_dimensions(
            x=x,
            edge_index=edge_index,
            aggregation_functions_per_x_dimension=[torch.mean],
            x_dimensions_to_ranges=[1],
            y_dimensions_to_ranges=[1],
        )

        for u in range(num_nodes):
            neighbours = [
                v for v in range(num_nodes)
                if distance_in_donut(u, v, modulo_num) == 1
            ]
            expected_mean = sum(neighbours) / len(neighbours) if neighbours else 0.0
            assert y[u, 0].item() == pytest.approx(expected_mean, abs=1e-4), \
                f"Node {u}: expected mean {expected_mean}, got {y[u, 0].item()}"

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_aggregate_max_aggregation(self, width, k_range):
        """Custom max aggregation on the donut graph."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        x = torch.arange(num_nodes).float().unsqueeze(1)

        def max_fn(t):
            return torch.max(t)

        y = aggregate_ranges_in_dimensions(
            x=x,
            edge_index=edge_index,
            aggregation_functions_per_x_dimension=[max_fn],
            x_dimensions_to_ranges=[1],
            y_dimensions_to_ranges=[1],
        )

        for u in range(num_nodes):
            neighbours = [
                v for v in range(num_nodes)
                if distance_in_donut(u, v, modulo_num) == 1
            ]
            expected_max = float(max(neighbours)) if neighbours else 0.0
            assert y[u, 0].item() == pytest.approx(expected_max), \
                f"Node {u}: expected max {expected_max}, got {y[u, 0].item()}"

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_aggregate_mismatched_dimensions_raises(self, width, k_range):
        """x_dimensions_to_ranges length mismatch with x.shape[1] should raise."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        x = torch.ones(num_nodes, 2)

        with pytest.raises(AssertionError):
            aggregate_ranges_in_dimensions(
                x=x,
                edge_index=edge_index,
                aggregation_functions_per_x_dimension=[torch.sum],
                x_dimensions_to_ranges=[1],   # length 1 ≠ x.shape[1] = 2
                y_dimensions_to_ranges=[1],
            )

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_aggregate_multiple_ranges_multiple_dimensions(self, width, k_range):
        """Three feature dims mapped to three ranges, verified against brute-force."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width

        x = torch.stack(
            [torch.arange(num_nodes).float(),
             torch.arange(num_nodes).float() * 2,
             torch.arange(num_nodes).float() * 3],
            dim=1,
        )

        x_dim_to_ranges = [1, 2, 3]
        y_dim_to_ranges = [1, 2, 3]

        y = aggregate_ranges_in_dimensions(
            x=x,
            edge_index=edge_index,
            aggregation_functions_per_x_dimension=[torch.sum, torch.sum, torch.sum],
            x_dimensions_to_ranges=x_dim_to_ranges,
            y_dimensions_to_ranges=y_dim_to_ranges,
        )

        ranges_to_x_dim = {1: 0, 2: 1, 3: 2}
        true_y = torch.zeros((num_nodes, 3))
        for u in range(num_nodes):
            for j, k in enumerate(y_dim_to_ranges):
                neighbours = [
                    v for v in range(num_nodes)
                    if distance_in_donut(u, v, modulo_num) == k
                ]
                if neighbours:
                    true_y[u, j] = torch.sum(x[torch.tensor(neighbours), ranges_to_x_dim[k]])

        assert torch.allclose(y, true_y), \
            "Multi-range multi-dimension aggregation produced incorrect results"

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_aggregate_zero_features(self, width, k_range):
        """With all-zero features, aggregation output should be all zeros."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        x = torch.zeros(num_nodes, 1)

        y = aggregate_ranges_in_dimensions(
            x=x,
            edge_index=edge_index,
            aggregation_functions_per_x_dimension=[torch.sum],
            x_dimensions_to_ranges=[1],
            y_dimensions_to_ranges=[1],
        )

        assert torch.allclose(y, torch.zeros(num_nodes, 1))

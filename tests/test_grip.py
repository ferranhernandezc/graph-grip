import pytest
import torch

from graph_grip.grip import generate_grip
from graph_grip.trip import generate_trip
from graph_grip.utils import distance_in_donut, donut_graph, get_donut_modulo_number


class MockDistribution:
    """Deterministic sampler that always returns a fixed value."""
    def __init__(self, value=1.0):
        self.value = value

    def sample(self, sample_shape):
        return torch.full(sample_shape, float(self.value))


class TestGenerateGrip:

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_output_shapes(self, width, k_range):
        """x and y should have correct shapes based on nodes and range config."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))

        x, y = generate_grip(
            nodes=nodes,
            edge_index=edge_index,
            x_dimensions_to_ranges=[1, 2],
            y_dimensions_to_ranges=[1, 2],
            samplers_and_functions=[
                (MockDistribution(1), torch.sum),
                (MockDistribution(2), torch.sum),
            ],
        )

        assert x.shape == (num_nodes, 2)
        assert y.shape == (num_nodes, 2)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_output_types(self, width, k_range):
        """Both x and y should be float tensors."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        nodes = list(range(modulo_num * width))

        x, y = generate_grip(
            nodes=nodes,
            edge_index=edge_index,
        )

        assert isinstance(x, torch.Tensor)
        assert isinstance(y, torch.Tensor)
        assert x.dtype == torch.float32
        assert y.dtype == torch.float32

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_defaults(self, width, k_range):
        """Calling with only nodes and edge_index (all defaults) should work
        and produce d_x=1, d_y=1."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))

        x, y = generate_grip(nodes=nodes, edge_index=edge_index)

        assert x.shape == (num_nodes, 1)
        assert y.shape == (num_nodes, 1)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_deterministic_sampler_produces_constant_features(self, width, k_range):
        """With a deterministic sampler the feature matrix should be constant."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))
        c = 3.0

        x, _ = generate_grip(
            nodes=nodes,
            edge_index=edge_index,
            x_dimensions_to_ranges=[1],
            y_dimensions_to_ranges=[1],
            samplers_and_functions=[(MockDistribution(c), torch.sum)],
        )

        assert torch.all(x == c)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_aggregation_with_constant_features(self, width, k_range):
        """With constant features and sum aggregation, y[u] should equal
        (number of neighbours at distance k) * constant."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))
        c = 2.0

        _, y = generate_grip(
            nodes=nodes,
            edge_index=edge_index,
            x_dimensions_to_ranges=[1],
            y_dimensions_to_ranges=[1],
            samplers_and_functions=[(MockDistribution(c), torch.sum)],
        )

        for u in range(num_nodes):
            count = sum(
                1 for v in range(num_nodes)
                if distance_in_donut(u, v, modulo_num) == 1
            )
            assert y[u, 0].item() == pytest.approx(count * c), (
                f"Node {u}: expected {count * c}, got {y[u, 0].item()}"
            )

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_final_combination_applied(self, width, k_range):
        """When final_combination is given, y should be transformed by it."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))

        _, y_raw = generate_grip(
            nodes=nodes,
            edge_index=edge_index,
            x_dimensions_to_ranges=[1],
            y_dimensions_to_ranges=[1],
            samplers_and_functions=[(MockDistribution(1), torch.sum)],
            final_combination=None,
        )

        _, y_transformed = generate_grip(
            nodes=nodes,
            edge_index=edge_index,
            x_dimensions_to_ranges=[1],
            y_dimensions_to_ranges=[1],
            samplers_and_functions=[(MockDistribution(1), torch.sum)],
            final_combination=lambda t: t * 2 + 1,
        )

        assert torch.allclose(y_transformed, y_raw * 2 + 1)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_single_sampler_tuple_broadcast(self, width, k_range):
        """Passing a single (Distribution, fn) tuple (not a list) should
        broadcast it across all x dimensions."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))

        x, y = generate_grip(
            nodes=nodes,
            edge_index=edge_index,
            x_dimensions_to_ranges=[1, 2],
            y_dimensions_to_ranges=[1, 2],
            samplers_and_functions=(MockDistribution(1), torch.sum),
        )

        assert x.shape == (num_nodes, 2)
        assert y.shape == (num_nodes, 2)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_mismatched_samplers_and_ranges_raises(self, width, k_range):
        """Length mismatch between x_dimensions_to_ranges and
        samplers_and_functions should raise."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        nodes = list(range(modulo_num * width))

        with pytest.raises(AssertionError):
            generate_grip(
                nodes=nodes,
                edge_index=edge_index,
                x_dimensions_to_ranges=[1, 2],
                y_dimensions_to_ranges=[1, 2],
                samplers_and_functions=[(MockDistribution(1), torch.sum)],
            )

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_multi_range_aggregation_correctness(self, width, k_range):
        """Full correctness check with multiple ranges and constant features."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))

        c0, c1 = 1.0, 5.0

        x, y = generate_grip(
            nodes=nodes,
            edge_index=edge_index,
            x_dimensions_to_ranges=[2, 1],
            y_dimensions_to_ranges=[1, 2],
            samplers_and_functions=[
                (MockDistribution(c0), torch.sum),
                (MockDistribution(c1), torch.sum),
            ],
        )

        # x_dim 0 (value c0) is mapped to range 2
        # x_dim 1 (value c1) is mapped to range 1
        # y_dim 0 aggregates at range 1 → uses x_dim 1 (c1)
        # y_dim 1 aggregates at range 2 → uses x_dim 0 (c0)
        for u in range(num_nodes):
            count_r1 = sum(1 for v in range(num_nodes) if distance_in_donut(u, v, modulo_num) == 1)
            count_r2 = sum(1 for v in range(num_nodes) if distance_in_donut(u, v, modulo_num) == 2)
            assert y[u, 0].item() == pytest.approx(count_r1 * c1)
            assert y[u, 1].item() == pytest.approx(count_r2 * c0)

    def test_generate_grip_with_disconnected_node(self) -> None:
        """Unit test to ensure disconnected nodes / empty neighborhoods are handled correctly.

        Constructs a simple graph with three nodes where the third node has no neighbors
        (i.e., it does not appear in edge_index). The test asserts that:
        * generate_grip runs without raising an error, and
        * the aggregated output for the disconnected node is a vector of zeros.
        """
        # Nodes 0 and 1 are connected; node 2 is disconnected (no edges involving node 2).
        nodes = [0, 1, 2]
        edge_index = torch.tensor(
            [
                [0, 1],  # source nodes
                [1, 0],  # target nodes
            ],
            dtype=torch.long,
        )

        # Call generate_grip with default parameters; this uses normal_aggregation_function.
        _, y = generate_grip(nodes=nodes, edge_index=edge_index)

        # Ensure we have one output per node.
        assert y.shape[0] == len(nodes)

        # The disconnected node (index 2) should have an all-zero aggregated output.
        isolated_node_index = 2
        assert torch.allclose(y[isolated_node_index], torch.zeros_like(y[isolated_node_index]))


class TestGenerateTrip:

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_trip_output_shapes(self, width, k_range):
        """TRIP is GRIP with a single range; x and y should be (n, 1)."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))

        x, y = generate_trip(
            nodes=nodes,
            edge_index=edge_index,
            k_range=2,
            sampler_and_function=(MockDistribution(1), torch.sum),
        )

        assert x.shape == (num_nodes, 1)
        assert y.shape == (num_nodes, 1)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_trip_matches_grip_single_range(self, width, k_range):
        """generate_trip should produce the same result as generate_grip
        called with a single range."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))
        k = 3

        sampler = MockDistribution(4)
        fn = torch.sum

        x_trip, y_trip = generate_trip(
            nodes=nodes,
            edge_index=edge_index,
            k_range=k,
            sampler_and_function=(sampler, fn),
        )

        x_grip, y_grip = generate_grip(
            nodes=nodes,
            edge_index=edge_index,
            x_dimensions_to_ranges=[k],
            y_dimensions_to_ranges=[k],
            samplers_and_functions=[(MockDistribution(4), fn)],
        )

        assert torch.allclose(x_trip, x_grip)
        assert torch.allclose(y_trip, y_grip)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_trip_aggregation_correctness(self, width, k_range):
        """Verify TRIP aggregation against brute-force donut distances."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))
        c = 7.0
        k = 2

        _, y = generate_trip(
            nodes=nodes,
            edge_index=edge_index,
            k_range=k,
            sampler_and_function=(MockDistribution(c), torch.sum),
        )

        for u in range(num_nodes):
            count = sum(
                1 for v in range(num_nodes)
                if distance_in_donut(u, v, modulo_num) == k
            )
            assert y[u, 0].item() == pytest.approx(count * c)

    @pytest.mark.parametrize("width, k_range", [(3, 7)])
    def test_trip_with_final_combination(self, width, k_range):
        """final_combination should be applied to TRIP output."""
        edge_index = donut_graph(width, k_range)
        modulo_num = get_donut_modulo_number(width, k_range)
        num_nodes = modulo_num * width
        nodes = list(range(num_nodes))

        _, y_raw = generate_trip(
            nodes=nodes,
            edge_index=edge_index,
            k_range=1,
            sampler_and_function=(MockDistribution(1), torch.sum),
        )

        _, y_combined = generate_trip(
            nodes=nodes,
            edge_index=edge_index,
            k_range=1,
            sampler_and_function=(MockDistribution(1), torch.sum),
            final_combination=lambda t: t ** 2,
        )

        assert torch.allclose(y_combined, y_raw ** 2)

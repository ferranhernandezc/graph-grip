import pytest
import torch

from graph_grip.sample_features import sample_features


class MockDistribution:
    def __init__(self, value=1.0):
        self.value = value

    def sample(self, sample_shape):
        return torch.full(sample_shape, float(self.value))

class TestSampleFeatures:

    def test_sample_features_shape(self):
        x = sample_features(
            n_nodes=4,
            d_x=3,
            samplers=MockDistribution(value=2),
        )

        assert x.shape == (4, 3)


    def test_sample_features_single_sampler_broadcast(self):
        x = sample_features(
            n_nodes=5,
            d_x=3,
            samplers=MockDistribution(value=7),
        )

        for j in range(3):
            assert torch.all(x[:, j] == 7)


    def test_sample_features_values_per_dimension(self):
        x = sample_features(
            n_nodes=3,
            d_x=2,
            samplers=[MockDistribution(value=1), MockDistribution(value=9)],
        )

        assert torch.all(x[:, 0] == 1)
        assert torch.all(x[:, 1] == 9)

    def test_output_is_float_tensor(self):
        """The returned tensor should be of float dtype."""
        x = sample_features(
            n_nodes=3,
            d_x=2,
            samplers=MockDistribution(value=4),
        )
        assert x.dtype == torch.float32

    def test_single_node(self):
        """Should work correctly with a single node."""
        x = sample_features(
            n_nodes=1,
            d_x=3,
            samplers=MockDistribution(value=5),
        )
        assert x.shape == (1, 3)
        assert torch.all(x == 5)

    def test_single_dimension(self):
        """Should work correctly with a single feature dimension."""
        x = sample_features(
            n_nodes=6,
            d_x=1,
            samplers=MockDistribution(value=3),
        )
        assert x.shape == (6, 1)
        assert torch.all(x == 3)

    def test_list_with_single_sampler(self):
        """Passing a list of length 1 for d_x=1 should behave correctly."""
        x = sample_features(
            n_nodes=4,
            d_x=1,
            samplers=[MockDistribution(value=11)],
        )
        assert x.shape == (4, 1)
        assert torch.all(x == 11)

    def test_different_values_per_dimension(self):
        """Each dimension should use its own sampler independently."""
        x = sample_features(
            n_nodes=4,
            d_x=4,
            samplers=[
                MockDistribution(value=10),
                MockDistribution(value=20),
                MockDistribution(value=30),
                MockDistribution(value=40),
            ],
        )
        for j, val in enumerate([10, 20, 30, 40]):
            assert torch.all(x[:, j] == val)

    def test_mismatched_samplers_raises(self):
        """Providing a list of samplers whose length != d_x should raise."""
        with pytest.raises(AssertionError):
            sample_features(
                n_nodes=3,
                d_x=2,
                samplers=[MockDistribution(value=1)],  # length 1 ≠ d_x=2
            )

    def test_mismatched_samplers_too_many_raises(self):
        """More samplers than dimensions should also raise."""
        with pytest.raises(AssertionError):
            sample_features(
                n_nodes=3,
                d_x=1,
                samplers=[MockDistribution(value=1), MockDistribution(value=2)],
            )

    def test_columns_are_independent(self):
        """Each column should only reflect its own sampler, not others."""
        x = sample_features(
            n_nodes=5,
            d_x=3,
            samplers=[
                MockDistribution(value=0),
                MockDistribution(value=100),
                MockDistribution(value=-1),
            ],
        )
        assert torch.all(x[:, 0] == 0)
        assert torch.all(x[:, 1] == 100)
        assert torch.all(x[:, 2] == -1)

    def test_large_n_nodes(self):
        """Verify shape and values hold for a larger number of nodes."""
        n = 1000
        x = sample_features(
            n_nodes=n,
            d_x=2,
            samplers=MockDistribution(value=42),
        )
        assert x.shape == (n, 2)
        assert torch.all(x == 42)

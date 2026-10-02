import torch
from torch_geometric.data import Data

from graph_grip.playground.long_range_measure import measure_long_range_interactions


class IdentityModel(torch.nn.Module):
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return x.sum(dim=1, keepdim=True)


class TestLongRangeMeasure:
    def test_measure_long_range_interactions_includes_isolated_nodes(self) -> None:
        x = torch.tensor([[1.0], [2.0], [3.0]])
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index)

        influences = measure_long_range_interactions(IdentityModel(), data)

        assert len(influences) == 3
        assert all(torch.isfinite(torch.tensor(influences)))

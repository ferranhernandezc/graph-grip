import torch

from graph_grip.playground.models import GCN2, PHDGN, SWAN
from graph_grip.playground.run_training_sweep import build_model


def _toy_graph() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(4, 3)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]],
        dtype=torch.long,
    )
    return x, edge_index


def test_build_model_supports_new_models() -> None:
    x, edge_index = _toy_graph()

    for model_name in ("GIN", "SWAN", "PHDGN"):
        model = build_model(
            model_name=model_name,
            initial_dim=x.size(1),
            hidden_dim=8,
            dim_targets=2,
            n_layers=2,
        )

        output = model(x, edge_index)

        assert output.shape == (x.size(0), 2)
        assert torch.isfinite(output).all()


def test_gcn2_runs_on_toy_graph() -> None:
    x, edge_index = _toy_graph()
    model = GCN2(initial_dim=x.size(1), hidden_dim=8, dim_targets=2, n_layers=2)

    output = model(x, edge_index)

    assert output.shape == (x.size(0), 2)
    assert torch.isfinite(output).all()


def test_models_accept_optional_edge_attributes() -> None:
    x, edge_index = _toy_graph()
    edge_attr = torch.randn(edge_index.size(1), 4)

    for model in (
        SWAN(initial_dim=3, hidden_dim=8, dim_targets=2, n_layers=2, edge_dim=4),
        PHDGN(initial_dim=3, hidden_dim=8, dim_targets=2, n_layers=2, edge_dim=4),
    ):
        output = model(x, edge_index, edge_attr=edge_attr)

        assert output.shape == (x.size(0), 2)
        assert torch.isfinite(output).all()
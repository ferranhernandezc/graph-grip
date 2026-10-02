import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, MessagePassing
from torch_geometric.utils import (
    add_self_loops,
    degree,
)

class SimpleGNN(torch.nn.Module):

    available_architectures = {"gcn": GCNConv}

    def __init__(self, initial_dim: int,
                 hidden_dim: int,
                 dim_targets: int,
                 n_layers: int = 2,
                 layer_architecture: str = "gcn",
                 graph_conv_kwargs: dict = None,
                 activation: torch.nn.Module = None,
                 dropout: float = 0,
                 residual: bool = True):
        super().__init__()
        graph_conv_kwargs = graph_conv_kwargs or {}

        self.activation = activation or nn.Tanh()
        self.residual = residual

        assert layer_architecture in self.available_architectures, (
            f"Layer architecture {layer_architecture} not available. The following are: {list(self.available_architectures.keys())}"
        )
        conv = self.available_architectures[layer_architecture]
        self.n_layers = n_layers
        if layer_architecture == "gin":
            self.gnn = nn.ModuleList(
                self.activation if i % 2 else conv(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.Tanh(),
                        nn.Linear(hidden_dim, hidden_dim),
                    ),
                    **graph_conv_kwargs,
                )
                for i in range(2 * n_layers)
            )
        else:
            self.gnn = nn.ModuleList(
                self.activation if i % 2 else conv(hidden_dim, hidden_dim, **graph_conv_kwargs)
                for i in range(2 * n_layers)
            )
        self.lin0 = nn.Linear(initial_dim, hidden_dim)
        self.linf = nn.Linear(hidden_dim, dim_targets)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout)
        x = self.lin0(x)
        x = self.activation(x)
        for i in range(self.n_layers):
            res = x
            x = F.dropout(x, self.dropout)
            x = self.gnn[2 * i](x=x, edge_index=edge_index)
            x = self.gnn[2 * i + 1](x)
            if self.residual:
                x = x + res

        return self.activation(self.linf(x))

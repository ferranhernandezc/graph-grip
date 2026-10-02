import networkx as nx
import torch
from torch.autograd.functional import jacobian
from torch_geometric.data import Data


def load_model(path: str) -> torch.nn.Module:
    """Load a model from a file. Assumes the full model (not just state_dict) was saved."""
    model = torch.load(path, weights_only=False)
    model.eval()
    return model


def get_jacobian(model: torch.nn.Module, data: Data) -> torch.Tensor:
    edge_index = data.edge_index

    def aux_model(x: torch.Tensor) -> torch.Tensor:
        return model(x, edge_index).reshape(-1)

    x = data.x
    jcb_flat = jacobian(aux_model, x)

    N, in_feat = x.shape
    out_dim = jcb_flat.shape[0] // N

    return jcb_flat.reshape(N, out_dim, N, in_feat).abs().sum(dim=1)


def measure_long_range_interactions(model: torch.nn.Module, data: Data, num_graphs: int = 10) -> list[float]:
    # data = sample_subgraph_data(data, num_graphs)  # ← subsample first

    nx_graph = torch_edge_index_to_nx_graph(data.edge_index)
    num_nodes = data.num_nodes if data.num_nodes is not None else data.x.shape[0]
    nx_graph.add_nodes_from(range(int(num_nodes)))
    all_dists = get_all_distances_clean(nx_graph)
    jcb = get_jacobian(model, data)
    return get_gradient_weighted_distance(jcb, all_dists)


def get_gradient_weighted_distance(jcb: torch.Tensor, all_dists: list[dict[int, int]]) -> list[float]:
    node_measures = []
    for node, dist_dict in enumerate(all_dists):
        norm_term = torch.abs(jcb[node]).sum()
        avg_dist = sum(
            torch.abs(jcb[node, node2, :]).sum() * dist
            for node2, dist in dist_dict.items()
        )
        node_measures.append((avg_dist / norm_term).item())
    return node_measures


def get_all_distances_clean(nx_graph: nx.Graph) -> list[dict[int, int]]:
    nodes = sorted(nx_graph.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    
    all_dists = [{} for _ in nodes]
    for node, length_dict in nx.all_pairs_shortest_path_length(nx_graph):
        all_dists[node_to_idx[node]] = {
            node_to_idx[neighbor]: dist 
            for neighbor, dist in length_dict.items()
        }
    return all_dists


def torch_edge_index_to_nx_graph(edge_index: torch.Tensor) -> nx.Graph:
    edge_list = [(u.item(), v.item()) for u, v in zip(edge_index[0], edge_index[1], strict=True)]
    return nx.from_edgelist(edge_list)

def sample_subgraph_data(data: Data , num_graphs: int) -> Data:
    sample_inds = get_subgraphs_inds(data.edge_index, num_graphs)

    new_data = Data(x = data.x[sample_inds],
                    y = data.y[sample_inds],
                    edge_index=get_subsampled_edge_index(data.edge_index, sample_inds))

    return new_data

def get_subsampled_edge_index(edge_index: torch.Tensor, sample_inds: list[int]) -> torch.Tensor:

    sample_inds_perm = torch.zeros(len(sample_inds))
    for i, ind in enumerate(sample_inds):
        sample_inds_perm[ind] = i

    sampled_edges_mask = torch.isin(edge_index[0], torch.tensor(sample_inds)) & torch.isin(edge_index[1], torch.tensor(sample_inds))

    new_edge_index = edge_index[:,sampled_edges_mask]
    new_edge_index[0] = sample_inds_perm[new_edge_index[0]]
    new_edge_index[1] = sample_inds_perm[new_edge_index[1]]

    return torch.tensor(new_edge_index)

def get_subgraphs_inds(edge_index: torch.Tensor, num_graphs: int) -> list[int]:
    graph = torch_edge_index_to_nx_graph(edge_index)
    conn_comps = list(nx.connected_components(graph))

    sample_inds = []
    for conn_comp in conn_comps[:num_graphs]:
        sample_inds += list(conn_comp)
    
    return sample_inds
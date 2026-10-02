# ruff: noqa: I001

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import torch


def _boltzmann_probabilities(support, center: float, stdev: float):
    support = np.asarray(support, dtype=float)
    if support.size == 0:
        raise ValueError("support must not be empty")
    if stdev <= 0:
        raise ValueError("stdev must be positive")

    weights = np.exp(-0.5 * ((support - center) / stdev) ** 2)
    probs = weights / weights.sum()
    return probs


def _boltzmann_mean_and_variance(support, center: float, stdev: float):
    probs = _boltzmann_probabilities(support, center, stdev)
    support = np.asarray(support, dtype=float)
    mean = float(np.sum(support * probs))
    variance = float(np.sum(((support - mean) ** 2) * probs))
    return mean, variance


def _solve_boltzmann_center(support, target_mean: float, stdev: float):
    support = np.asarray(support, dtype=float)
    if support.size == 0:
        raise ValueError("support must not be empty")
    if stdev <= 0:
        raise ValueError("stdev must be positive")

    center = float(target_mean)
    for _ in range(50):
        mean, variance = _boltzmann_mean_and_variance(support, center, stdev)
        error = mean - target_mean
        if abs(error) < 1e-12:
            break

        derivative = variance / (stdev**2)
        if derivative <= 0:
            break

        center -= error / derivative

    return center


def _normalize_graph_size(G: nx.Graph, target_nodes: int) -> nx.Graph:
    if target_nodes < 0:
        raise ValueError("target_nodes must be non-negative")

    G = nx.convert_node_labels_to_integers(G, first_label=0)
    current_nodes = G.number_of_nodes()

    if current_nodes > target_nodes:
        nodes_to_keep = list(range(target_nodes))
        G = G.subgraph(nodes_to_keep).copy()
    elif current_nodes < target_nodes:
        G.add_nodes_from(range(current_nodes, target_nodes))

    return nx.convert_node_labels_to_integers(G, first_label=0)


def sample_boltzmann(support, mean: float, stdev: float, size: int):
    center = _solve_boltzmann_center(support, mean, stdev)
    probs = _boltzmann_probabilities(support, center, stdev)
    return np.random.choice(support, size=size, p=probs)


def generate_expected_degree_graph(graph_size: int, support, mean: float, stdev: float) -> nx.Graph:
    support = np.asarray(support, dtype=float)

    center = _solve_boltzmann_center(support, mean, stdev)
    probs = _boltzmann_probabilities(support, center, stdev)
    avg_degree = float(np.sum(support * probs))

    retained_fraction = 1.0 - np.exp(-max(avg_degree - 1.0, 0.0))
    retained_fraction = float(np.clip(retained_fraction, 0.2, 1.0))

    node_budget = max(graph_size, int(np.ceil(graph_size / retained_fraction)))

    distr_deg = np.random.choice(support, size=node_budget, p=probs)
    G = nx.expected_degree_graph(distr_deg.tolist())

    if G.number_of_edges() == 0:
        return nx.empty_graph(graph_size)

    largest_cc = max(nx.connected_components(G), key=len)
    G = G.subgraph(largest_cc).copy()
    return nx.convert_node_labels_to_integers(G, first_label=0)

def generate_watts_strogatz_graph(graph_size: int, support, mean: float, stdev: float) -> nx.Graph:
    support = np.asarray(support, dtype=float)
    if support.size == 0:
        raise ValueError("support must not be empty")
    if graph_size < 3:
        return nx.empty_graph(graph_size)

    min_degree = int(np.min(support))
    max_degree = int(np.max(support))

    k = int(np.rint(mean))
    k = max(min_degree, min(max_degree, k))

    if k % 2 == 1:
        k = k + 1 if k < mean else k - 1

    k = max(2, min(k, graph_size - 1))
    if k % 2 == 1:
        k = k - 1 if k > 2 else k + 1
    k = max(2, min(k, graph_size - 1))

    if k >= graph_size:
        k = graph_size - 1
        if k % 2 == 1:
            k -= 1

    if k < 2:
        return nx.empty_graph(graph_size)

    p = float(np.clip(stdev / max(abs(mean), 1.0), 0.0, 1.0))
    G = nx.watts_strogatz_graph(graph_size, k, p)

    if G.number_of_edges() == 0:
        return nx.empty_graph(graph_size)

    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()

    return nx.convert_node_labels_to_integers(G, first_label=0)


def compute_distance_k_distribution(G: nx.Graph, k):
    if isinstance(k, int):
        if k < 0:
            raise ValueError("k must be non-negative")
        k_ranges = [range(k, k + 1)]
        single_k = True
    else:
        k_ranges = list(k)
        if not all(isinstance(r, range) for r in k_ranges):
            raise TypeError("k must be an int or a list of range objects")
        single_k = False

    distributions = {r: np.zeros(G.number_of_nodes()) for r in k_ranges}

    for source in G.nodes():
        lengths = nx.single_source_shortest_path_length(G, source)
        for distance_range in k_ranges:
            count_at_k = sum(1 for d in lengths.values() if d in distance_range)
            distributions[distance_range][count_at_k] += 1

    return next(iter(distributions.values())) if single_k else distributions


def compute_entropy(counts, n_observations: int = None, base: float = 2.0) -> float:
    counts = np.asarray(counts, dtype=float)

    if n_observations is None:
        n_observations = counts.sum()

    if n_observations <= 0:
        return 0.0

    probs = counts / n_observations
    probs = probs[probs > 0]

    entropy = -np.sum(probs * np.log(probs))
    if base != np.e:
        entropy /= np.log(base)

    return float(entropy)


def _format_value_for_name(value: float) -> str:
    return f"{value:.6g}".replace("-", "m").replace(".", "p")


def _graph_filename(model: str, graph_size: int, index: int, mean: float, stdev: float) -> str:
    return (
        f"graph_{model}_n{graph_size}_i{index:04d}"
        f"_mean{_format_value_for_name(mean)}_stdev{_format_value_for_name(stdev)}.pt"
    )


def main():
    parser = argparse.ArgumentParser(description="Generate random graphs.")
    parser.add_argument("--size", type=int, required=True, help="One target graph size.")
    parser.add_argument("--count", type=int, default=1, help="Number of graphs to generate per size.")
    parser.add_argument(
        "--min_degree",
        default=2,
        type=int,
        help="Minimum degree of the graph.",
    )
    parser.add_argument("--max_degree", type=int, required=True, help="Maximum degree of the graph.")
    parser.add_argument("--mean", type=float, required=True, help="Mean of the Boltzmann distribution.")
    parser.add_argument("--stdev", type=float, required=True, help="Standard deviation of the Boltzmann distribution.")
    parser.add_argument(
        "--model",
        choices=("expected_degree", "watts_strogatz"),
        default="expected_degree",
        help="Graph generation model to use.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default="./graph_grip/playground/exp_deg_graphs",
        help="Optional folder to save each generated graph as a file.",
    )

    args = parser.parse_args()

    if args.min_degree > args.max_degree:
        raise ValueError("--min_degree must be <= --max_degree")

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    support = np.arange(args.min_degree, args.max_degree + 1)

    print(
        f"Generating {args.count} graph(s) with size={args.size}, "
        f"degree range=[{args.min_degree}, {args.max_degree}], model={args.model}",
        flush=True,
    )

    edge_indices = []
    entropy_rows = []
    max_distances = []

    degree_means = []
    degree_stds = []
    node_counts = []
    edge_counts = []

    for index in range(1, args.count + 1):
        print(f"[{index}/{args.count}] Building graph structure...", flush=True)
        if args.model == "watts_strogatz":
            G = generate_watts_strogatz_graph(args.size, support, args.mean, args.stdev)
        else:
            G = generate_expected_degree_graph(args.size, support, args.mean, args.stdev)

        print(
            f"[{index}/{args.count}] Graph ready: nodes={G.number_of_nodes()} edges={G.number_of_edges()}",
            flush=True,
        )

        print(f"[{index}/{args.count}] Summarizing degree statistics...", flush=True)
        degrees = np.array([d for _, d in G.degree()], dtype=float)
        avg_degree = float(degrees.mean()) if degrees.size > 0 else 0.0
        std_degree = float(degrees.std(ddof=1)) if degrees.size > 1 else 0.0

        degree_means.append(avg_degree)
        degree_stds.append(std_degree)
        node_counts.append(G.number_of_nodes())
        edge_counts.append(G.number_of_edges())

        print(f"[{index}/{args.count}] Converting edge list to tensor...", flush=True)
        edge_index = torch.tensor(list(G.edges()), dtype=torch.long).t().contiguous()
        if edge_index.numel() == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

        if args.output_dir is not None:
            graph_path = args.output_dir / _graph_filename(args.model, args.size, index, args.mean, args.stdev)
            torch.save(
                {
                    "edge_index": edge_index,
                    "num_nodes": G.number_of_nodes(),
                    "model": args.model,
                    "size": args.size,
                    "mean": args.mean,
                    "stdev": args.stdev,
                },
                graph_path,
            )

        edge_indices.append(edge_index)

        print(f"[{index}/{args.count}] Computing shortest-path summaries...", flush=True)
        max_dist = (
            max(max(nx.single_source_shortest_path_length(G, source).values()) for source in G.nodes())
            if G.number_of_nodes() > 0
            else 0
        )
        max_distances.append(max_dist)

        current_entropies = {}
        print(f"[{index}/{args.count}] Computing entropy metrics up to k={max_dist}...", flush=True)
        for k in range(1, max_dist + 1):
            dist_counts = compute_distance_k_distribution(G, k)
            current_entropies[k] = compute_entropy(dist_counts)

        entropy_rows.append(current_entropies)
        print(f"[{index}/{args.count}] Finished graph {index}/{args.count}", flush=True)

    def _mean_std(values):
        values = np.asarray(values, dtype=float)
        mean = float(values.mean()) if values.size > 0 else 0.0
        stdev = float(values.std(ddof=1)) if values.size > 1 else 0.0
        return mean, stdev

    mean_avg_degree, std_avg_degree = _mean_std(degree_means)
    mean_std_degree, std_std_degree = _mean_std(degree_stds)
    mean_nodes, std_nodes = _mean_std(node_counts)
    mean_edges, std_edges = _mean_std(edge_counts)

    print("Finished generating graphs. Aggregate statistics:", flush=True)
    print(f"avg_degree: mean={mean_avg_degree:.6f} stdev={std_avg_degree:.6f}")
    print(f"std_degree: mean={mean_std_degree:.6f} stdev={std_std_degree:.6f}")
    print(f"nodes: mean={mean_nodes:.6f} stdev={std_nodes:.6f}")
    print(f"edges: mean={mean_edges:.6f} stdev={std_edges:.6f}")

    common_max = min(max_distances) if max_distances else 0

    for k in range(1, common_max + 1):
        values = [row[k] for row in entropy_rows if k in row]
        mean_entropy = float(np.mean(values)) if values else 0.0
        std_entropy = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        print(f"k={k} avg_entropy={mean_entropy:.6f} stdev={std_entropy:.6f}")


if __name__ == "__main__":
    main()

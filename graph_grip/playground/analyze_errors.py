import argparse
import json
import os

import networkx as nx
import numpy as np
import torch
from numba import prange

from torch_geometric.data import Data
from run_training_sweep import load_trained_model, donut_warehouse
from long_range_measure import measure_long_range_interactions
from graph_grip.trip import generate_trip
from graph_grip.playground.trip_distributions import TRIP_DISTRIBUTIONS
from graph_grip.grip import generate_grip


def to_networkx_graph(obj):
    if isinstance(obj, nx.Graph):
        return obj

    # PyG-like object
    if hasattr(obj, "edge_index"):
        edge_index = obj.edge_index
        num_nodes = int(getattr(obj, "num_nodes", edge_index.max().item() + 1))
    # dict-like object
    elif isinstance(obj, dict) and "edge_index" in obj:
        edge_index = obj["edge_index"]
        num_nodes = int(obj.get("num_nodes", edge_index.max().item() + 1))
    else:
        raise TypeError(f"Unsupported graph object type: {type(obj)}")

    edge_index = edge_index.cpu().numpy()
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(zip(edge_index[0], edge_index[1], strict=True))
    return G


def _balanced_forman_curvature(A, A2, d_in, d_out, N, C):
    for i in prange(N):
        for j in prange(N):
            if A[i, j] == 0:
                C[i, j] = 0
                continue

            if d_in[i] > d_out[j]:
                d_max = d_in[i]
                d_min = d_out[j]
            else:
                d_max = d_out[j]
                d_min = d_in[i]

            if d_max * d_min == 0:
                C[i, j] = 0
                continue

            sharp_ij = 0
            lambda_ij = 0
            for k in range(N):
                TMP = A[k, j] * (A2[i, k] - A[i, k]) * A[i, j]
                if TMP > 0:
                    sharp_ij += 1
                    if TMP > lambda_ij:
                        lambda_ij = TMP

                TMP = A[i, k] * (A2[k, j] - A[k, j]) * A[i, j]
                if TMP > 0:
                    sharp_ij += 1
                    if TMP > lambda_ij:
                        lambda_ij = TMP

            C[i, j] = (
                (2 / d_max)
                + (2 / d_min)
                - 2
                + (2 / d_max + 1 / d_min) * A2[i, j] * A[i, j]
            )
            if lambda_ij > 0:
                C[i, j] += sharp_ij / (d_max * lambda_ij)


def balanced_forman_curvature(A, C=None):
    N = A.shape[0]
    A2 = np.matmul(A, A)
    d_in = A.sum(axis=0)
    d_out = A.sum(axis=1)
    if C is None:
        C = np.zeros((N, N))

    _balanced_forman_curvature(A, A2, d_in, d_out, N, C)
    return C


def per_node_curvature(G):
    N = max(G.nodes()) + 1 if len(G.nodes()) > 0 else 0
    A = np.zeros(shape=(N, N))
    for i, j in G.edges():
        if i != j:
            A[i, j] = A[j, i] = 1.0

    C = np.zeros((N, N))
    balanced_forman_curvature(A, C)

    # Compute mean per-node curvature
    C_sum = C.sum(axis=1)
    degrees = A.sum(axis=1)
    degrees[degrees == 0] = 1
    return C_sum / degrees


def load_dataset_with_graphs(input_file, data_root, on_the_fly_cycles=False, cycle_size=30):
    with open(input_file, "r", encoding="utf-8") as f:
        results_exp_deg = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(results_exp_deg)} records from {input_file}")

    graph_cache = {}
    for rec in results_exp_deg:
        graph_file = rec["graph_file"]
        
        if on_the_fly_cycles:
            if graph_file not in graph_cache:
                edge_index = donut_warehouse(num_donuts=1, width=1, k_cycle=cycle_size).to(torch.int64)
                graph_cache[graph_file] = to_networkx_graph({"edge_index": edge_index})
            rec["nx_graph"] = graph_cache[graph_file]
        else:
            graph_path = (
                graph_file
                if os.path.isabs(graph_file)
                else os.path.join(data_root, graph_file)
            )

            if graph_path not in graph_cache:
                loaded_graph = torch.load(graph_path, map_location="cpu")
                graph_cache[graph_path] = to_networkx_graph(loaded_graph)

            rec["nx_graph"] = graph_cache[graph_path]

    print(
        f"Attached nx_graph to {len(results_exp_deg)} records "
        f"({len(graph_cache)} unique graph files loaded)."
    )
    return results_exp_deg


def main():
    parser = argparse.ArgumentParser(
        description="Compute correlation between per-node curvature and node errors."
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default="results_exp_deg.jsonl",
        help="Path to the input JSONL file containing node errors and graph identifiers.",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="exp_deg_graphs",
        help="Root directory where the graph files are stored.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="curvature_correlations.jsonl",
        help="Path to save the resulting correlations.",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="./models_saved_cycles",
        help="Directory where models are saved. Used for long_range_measure.",
    )
    parser.add_argument(
        "--num_lr_samples",
        type=int,
        default=10,
        help="Number of records to compute long_range_measure on (uses Jacobian so it is slow).",
    )
    parser.add_argument(
        "--on_the_fly_cycles",
        action="store_true",
        help="Generate cycles with donut_warehouse dynamically instead of loading from dir",
    )
    parser.add_argument(
        "--cycle_size",
        type=int,
        default=30,
        help="Size of the cycle graph to generate",
    )
    parser.add_argument(
        "--generator",
        type=str,
        choices=["trip", "grip"],
        default="trip",
        help="Which data generator to use for LR computations: `trip` (default) or `grip`.",
    )

    args = parser.parse_args()

    base_dir = os.path.dirname(args.input_file) or "."
    data_root = args.data_root
    if not os.path.isabs(data_root):
        data_root = os.path.join(base_dir, data_root)

    model_dir = args.model_dir
    if not os.path.isabs(model_dir):
        model_dir = os.path.join(base_dir, model_dir)

    results_exp_deg = load_dataset_with_graphs(
        args.input_file, data_root, args.on_the_fly_cycles, args.cycle_size
    )

    output_results = []
    lr_count = 0
    curvature_cache = {}
    
    for idx, rec in enumerate(results_exp_deg):
        graph = rec["nx_graph"]
        graph_file = rec.get("graph_file")
        node_errors = rec.get("node_errors", [])

        if not node_errors or len(graph.nodes()) == 0:
            continue

        if graph_file not in curvature_cache:
            curvature_cache[graph_file] = per_node_curvature(graph)
            
        curv_nodes = curvature_cache[graph_file]

        min_len = min(len(curv_nodes), len(node_errors))
        if min_len > 1:
            try:
                # If all node curvatures are the same (like in a symmetric cycle graph) they have 0 variance,
                # causing np.corrcoef to return nan and potentially print RuntimeWarnings. 
                # Same applies for node_errors if they happen to be uniform.
                with np.errstate(invalid='ignore'):
                    corr_coef = np.corrcoef(curv_nodes[:min_len], node_errors[:min_len])[0, 1]
                    if np.isnan(corr_coef):
                        corr_coef = 0.0 # Force 0 correlation instead of nan when variance is 0
            except Exception:
                corr_coef = 0.0
        else:
            corr_coef = 0.0

        out_rec = {}
        for k, v in rec.items():
            # Keep identifying scalar properties like file, params, etc.
            if isinstance(v, (int, float, str, bool)):
                out_rec[k] = v

        out_rec["correlation_curvature_error"] = corr_coef

        # Compute Long-Range measure optionally
        if lr_count < args.num_lr_samples:
            model_file = rec.get("model_file")
            distribution = rec.get("distribution")
            k_problem = rec.get("k_problem")

            if model_file and distribution and k_problem:
                model_path = os.path.join(model_dir, model_file)
                if os.path.exists(model_path):
                    try:
                        model = load_trained_model(model_path)
                        
                        # Generate data X
                        edge_index = torch.tensor(list(graph.edges()), dtype=torch.long).t().contiguous()
                        if edge_index.numel() == 0:
                            edge_index = torch.empty((2, 0), dtype=torch.long)
                        else:
                            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
                        
                        sampler_and_function = TRIP_DISTRIBUTIONS.get(distribution)
                        if sampler_and_function:
                            if args.generator == "trip":
                                x, y = generate_trip(
                                    nodes=list(range(len(graph.nodes()))),
                                    edge_index=edge_index,
                                    k_range=k_problem,
                                    sampler_and_function=sampler_and_function,
                                )
                            else:
                                x, y = generate_grip(
                                    nodes=list(range(len(graph.nodes()))),
                                    edge_index=edge_index,
                                    x_dimensions_to_ranges=list(range(1, k_problem+1)),
                                    y_dimensions_to_ranges=list(range(1, k_problem+1)),
                                    samplers_and_functions=sampler_and_function,
                                    final_combination=lambda y: torch.sum(y, axis=1)**(1/3)
                                )
                            data = Data(x=x, edge_index=edge_index, num_nodes=len(graph.nodes()))
                            
                            with torch.no_grad():
                                pred = model(data.x, data.edge_index)
                            new_node_errors = ((pred - y) ** 2).mean(dim=1).tolist()
                            
                            lr_nodes = measure_long_range_interactions(model, data, num_graphs=1)
        
                            min_len_lr = min(len(lr_nodes), len(new_node_errors))
                            if min_len_lr > 1:
                                out_rec["mean_long_range"] = float(np.mean(lr_nodes[:min_len_lr]))
                                with np.errstate(invalid='ignore'):
                                    corr_coef_lr = np.corrcoef(lr_nodes[:min_len_lr], new_node_errors[:min_len_lr])[0, 1]
                                    if np.isnan(corr_coef_lr):
                                        corr_coef_lr = 0.0
                                out_rec["correlation_lr_error"] = corr_coef_lr
                                lr_count += 1
                                print(f"[{idx}] Computed LR for {lr_count}/{args.num_lr_samples} (model: {model_file}) | LR Corr: {corr_coef_lr:.4f} | Mean LR: {out_rec['mean_long_range']:.4f}")
                            else:
                                out_rec["correlation_lr_error"] = 0.0
                                out_rec["mean_long_range"] = 0.0
                    except Exception as e:
                        print(f"Failed LR compute for {model_file}: {e}")
                        out_rec["correlation_lr_error"] = 0.0
                        out_rec["mean_long_range"] = 0.0
                else:
                    print(f"Skipping LR for {model_file}: path not found {model_path}")
                    out_rec["correlation_lr_error"] = 0.0
                    out_rec["mean_long_range"] = 0.0

        # print(f"[{idx}] Correlation curvature-error: {corr_coef:.4f} | Record keys: {list(out_rec.keys())}")
        output_results.append(out_rec)

    with open(args.output_file, "w") as f:
        for item in output_results:
            f.write(json.dumps(item) + "\n")

    print(f"Computed correlations and saved {len(output_results)} records to {args.output_file}")


if __name__ == "__main__":
    main()

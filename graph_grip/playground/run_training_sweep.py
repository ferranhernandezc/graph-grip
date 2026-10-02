from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import torch
from torch_geometric.data import Data

from graph_grip.playground.models import ADGN, GCN2, PHDGN, SWAN, GraphCON, SimpleGNN
from graph_grip.playground.train import evaluate, train
from graph_grip.playground.trip_distributions import TRIP_DISTRIBUTIONS
from graph_grip.trip import generate_trip
from graph_grip.grip import generate_grip
from graph_grip.utils import donut_graph


def donut_warehouse(num_donuts: int, width: int, k_cycle: int):

    edge_index = donut_graph(width, k_cycle)

    for _ in range(num_donuts-1):
        edge_index = torch.cat((edge_index,edge_index.max()+1+donut_graph(width, k_cycle)), dim=1)
    return edge_index

def _load_edge_index(graph_path: Path) -> torch.Tensor:
    loaded_graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    if isinstance(loaded_graph, dict):
        edge_index = loaded_graph["edge_index"]
    elif isinstance(loaded_graph, Data):
        edge_index = loaded_graph.edge_index
    else:
        edge_index = loaded_graph

    if not isinstance(edge_index, torch.Tensor):
        raise TypeError(f"Expected a tensor or dict with edge_index in {graph_path}")

    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    return edge_index.to(dtype=torch.long, device="cpu")


def _concatenate_graphs(graph_files: list[Path]) -> torch.Tensor:
    edge_index = None
    node_offset = 0

    for graph_file in graph_files:
        next_edge_index = _load_edge_index(graph_file)
        if next_edge_index.numel() == 0:
            continue

        if edge_index is None:
            edge_index = next_edge_index.clone()
            node_offset = int(edge_index.max().item()) + 1
            continue

        edge_index = torch.cat((edge_index, next_edge_index + node_offset), dim=1)
        node_offset += int(next_edge_index.max().item()) + 1

    if edge_index is None:
        return torch.empty((2, 0), dtype=torch.long)

    return edge_index


def split_graph_warehouse(graph_dir: Path, test_fraction: float = 0.2,
                          num_donuts: int = 5, k_cycle: int = 3, width: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    if graph_dir is None or graph_dir == "None":
        edge_index = donut_warehouse(num_donuts=num_donuts, k_cycle=k_cycle, width=width)
        return edge_index, edge_index

    graph_files = sorted(graph_dir.glob("*.pt"))
    if not graph_files:
        raise FileNotFoundError(f"No .pt graph files found in {graph_dir}")

    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")

    if len(graph_files) < 2:
        raise ValueError("Need at least two graph files to make a train/test split")

    num_test = max(1, int(round(len(graph_files) * test_fraction)))
    num_test = min(num_test, len(graph_files) - 1)

    test_files = graph_files[-num_test:]
    train_files = graph_files[:-num_test]

    return _concatenate_graphs(train_files), _concatenate_graphs(test_files)


def build_model(
    model_name: str,
    initial_dim: int,
    hidden_dim: int,
    dim_targets: int,
    n_layers: int,
    residual: bool = True,
) -> torch.nn.Module:
    normalized_name = model_name.replace("_", "").replace("-", "").lower()

    if normalized_name == "gcn":
        return SimpleGNN(
            initial_dim=initial_dim,
            hidden_dim=hidden_dim,
            dim_targets=dim_targets,
            n_layers=n_layers,
            layer_architecture="gcn",
            residual=residual,
        )

    if normalized_name == "gcn2":
        return GCN2(
            initial_dim=initial_dim,
            hidden_dim=hidden_dim,
            dim_targets=dim_targets,
            n_layers=n_layers,
        )

    if normalized_name == "adgn":
        return ADGN(
            initial_dim=initial_dim,
            hidden_dim=hidden_dim,
            dim_targets=dim_targets,
            n_layers=n_layers,
        )

    if normalized_name == "graphcon":
        return GraphCON(
            initial_dim=initial_dim,
            hidden_dim=hidden_dim,
            dim_targets=dim_targets,
            n_layers=n_layers,
        )

    if normalized_name == "gin":
        return SimpleGNN(
            initial_dim=initial_dim,
            hidden_dim=hidden_dim,
            dim_targets=dim_targets,
            n_layers=n_layers,
            layer_architecture="gin",
            residual=residual,
        )

    if normalized_name == "swan":
        return SWAN(
            initial_dim=initial_dim,
            hidden_dim=hidden_dim,
            dim_targets=dim_targets,
            n_layers=n_layers,
        )

    if normalized_name == "phdgn":
        return PHDGN(
            initial_dim=initial_dim,
            hidden_dim=hidden_dim,
            dim_targets=dim_targets,
            n_layers=n_layers,
        )

    raise ValueError(f"Unknown model name: {model_name}")


def _model_filename(model_name: str, k_problem: int, n_layers: int, trial: int, distribution_name: str, residual: bool) -> str:
    return f"{model_name}_k{k_problem}_layers{n_layers}_trial{trial:02d}_{distribution_name}_res{residual}.pt"


def save_trained_model(
    model: torch.nn.Module,
    save_path: Path,
    *,
    model_name: str,
    initial_dim: int,
    hidden_dim: int,
    dim_targets: int,
    n_layers: int,
    k_problem: int,
    trial: int,
    distribution_name: str,
    residual: bool,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "initial_dim": initial_dim,
            "hidden_dim": hidden_dim,
            "dim_targets": dim_targets,
            "n_layers": n_layers,
            "k_problem": k_problem,
            "trial": trial,
            "distribution": distribution_name,
            "residual": residual,
            "state_dict": model.state_dict(),
        },
        save_path,
    )


def load_trained_model(checkpoint_path: Path) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(
        model_name=checkpoint["model_name"],
        initial_dim=checkpoint["initial_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        dim_targets=checkpoint["dim_targets"],
        n_layers=checkpoint["n_layers"],
        residual=checkpoint.get("residual", True),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def run_experiment(
    model_name: str,
    k_problem: int,
    n_layers: int,
    train_edge_index: torch.Tensor,
    test_edge_index: torch.Tensor,
    hidden_dim: int,
    lr: float,
    epochs: int,
    trial: int,
    residual: bool = True,
    sampler_and_function: tuple | None = None,
    distribution_name: str = "normal",
    model_dir: Path | None = None,
    generator: str = "trip",
) -> dict[str, object]:
    train_num_nodes = int(train_edge_index.max().item()) + 1 if train_edge_index.numel() > 0 else 0
    test_num_nodes = int(test_edge_index.max().item()) + 1 if test_edge_index.numel() > 0 else 0
    final_comb = lambda y: (torch.sum(y, axis=1, keepdim=True))**1/3

    # Choose which generator to use: `generate_trip` (default) or `generate_grip`.
    if generator == "trip":
        x, y = generate_trip(
            nodes=list(range(train_num_nodes)),
            edge_index=train_edge_index,
            k_range=k_problem,
            sampler_and_function=sampler_and_function,
        )
    elif generator == "grip":
        x, y = generate_grip(
            nodes=list(range(train_num_nodes)),
            edge_index=train_edge_index,
            x_dimensions_to_ranges=list(range(1, k_problem+1)),
            y_dimensions_to_ranges=list(range(1, k_problem+1)),
            samplers_and_functions=sampler_and_function,
            final_combination=final_comb,
        )
    else:
        raise ValueError(f"Unknown generator: {generator}")

    train_mask = torch.ones(y.shape[0], dtype=torch.bool)
    model = build_model(
        model_name=model_name,
        initial_dim=x.shape[1],
        hidden_dim=hidden_dim,
        dim_targets=y.shape[1],
        n_layers=n_layers,
        residual=residual,
    )

    if generator == "trip":
        initial_test_x, initial_test_y = generate_trip(
            nodes=list(range(test_num_nodes)),
            edge_index=test_edge_index,
            k_range=k_problem,
            sampler_and_function=sampler_and_function,
        )
    else:
        initial_test_x, initial_test_y = generate_grip(
            nodes=list(range(test_num_nodes)),
            edge_index=test_edge_index,
            x_dimensions_to_ranges=list(range(1, k_problem+1)),
            y_dimensions_to_ranges=list(range(1, k_problem+1)),
            samplers_and_functions=sampler_and_function,
            final_combination=final_comb
        )

    initial_mse = evaluate(model, initial_test_x, initial_test_y, test_edge_index, torch.ones(initial_test_y.shape[0], dtype=torch.bool))
    trained_model, losses = train(
        model=model,
        x=x,
        y=y,
        edge_index=train_edge_index,
        lr=lr,
        epoch=epochs,
        train_mask=train_mask,
    )
    if generator == "trip":
        final_test_x, final_test_y = generate_trip(
            nodes=list(range(test_num_nodes)),
            edge_index=test_edge_index,
            k_range=k_problem,
            sampler_and_function=sampler_and_function,
        )
    else:
        final_test_x, final_test_y = generate_grip(
            nodes=list(range(test_num_nodes)),
            edge_index=test_edge_index,
            x_dimensions_to_ranges=list(range(1, k_problem+1)),
            y_dimensions_to_ranges=list(range(1, k_problem+1)),
            samplers_and_functions=sampler_and_function,
            final_combination=final_comb,
        )
    final_mse = evaluate(
        trained_model,
        final_test_x,
        final_test_y,
        test_edge_index,
        torch.ones(final_test_y.shape[0], dtype=torch.bool),
    )

    if model_dir is not None:
        save_trained_model(
            trained_model,
            model_dir / _model_filename(model_name, k_problem, n_layers, trial, distribution_name, residual),
            model_name=model_name,
            initial_dim=x.shape[1],
            hidden_dim=hidden_dim,
            dim_targets=y.shape[1],
            n_layers=n_layers,
            k_problem=k_problem,
            trial=trial,
            distribution_name=distribution_name,
            residual=residual,
        )

    print(f"Trial {trial} | Initial MSE: {initial_mse:.6f} | Final MSE: {final_mse:.6f}")

    return {
        "model_name": model_name,
        "k_problem": k_problem,
        "n_layers": n_layers,
        "residual": residual,
        "trial": trial,
        "num_nodes": train_num_nodes,
        "num_edges": int(train_edge_index.shape[1]),
        "initial_mse": initial_mse,
        "final_mse": final_mse,
        "final_loss": losses[-1],
        "min_loss": min(losses),
        "epochs": epochs,
        "losses": losses,
        "distribution": distribution_name,
    }


def mean_and_stdev(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0

    return statistics.mean(values), statistics.stdev(values)


def summarize_trials(trial_results: list[dict[str, object]]) -> dict[str, object]:
    initial_mses = [float(result["initial_mse"]) for result in trial_results]
    final_mses = [float(result["final_mse"]) for result in trial_results]
    final_losses = [float(result["final_loss"]) for result in trial_results]
    min_losses = [float(result["min_loss"]) for result in trial_results]

    initial_mse_mean, initial_mse_stdev = mean_and_stdev(initial_mses)
    final_mse_mean, final_mse_stdev = mean_and_stdev(final_mses)
    final_loss_mean, final_loss_stdev = mean_and_stdev(final_losses)
    min_loss_mean, min_loss_stdev = mean_and_stdev(min_losses)

    first_result = trial_results[0]

    return {
        "model_name": first_result["model_name"],
        "k_problem": first_result["k_problem"],
        "n_layers": first_result["n_layers"],
        "residual": first_result["residual"],
        "distribution": first_result.get("distribution", "normal"),
        "repeats": len(trial_results),
        "num_nodes": first_result["num_nodes"],
        "num_edges": first_result["num_edges"],
        "epochs": first_result["epochs"],
        "initial_mse_mean": initial_mse_mean,
        "initial_mse_stdev": initial_mse_stdev,
        "final_mse_mean": final_mse_mean,
        "final_mse_stdev": final_mse_stdev,
        "final_loss_mean": final_loss_mean,
        "final_loss_stdev": final_loss_stdev,
        "min_loss_mean": min_loss_mean,
        "min_loss_stdev": min_loss_stdev,
        "trials": trial_results,
    }


def write_results(results: list[dict[str, object]], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "loss_summary.csv"
    history_path = output_dir / "loss_history.jsonl"

    with summary_path.open("w", newline="") as summary_file:
        fieldnames = [
            "model_name",
            "k_problem",
            "n_layers",
            "residual",
            "distribution",
            "repeats",
            "num_nodes",
            "num_edges",
            "initial_mse_mean",
            "initial_mse_stdev",
            "final_mse_mean",
            "final_mse_stdev",
            "final_loss_mean",
            "final_loss_stdev",
            "min_loss_mean",
            "min_loss_stdev",
            "epochs",
        ]
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result[key] for key in fieldnames})

    with history_path.open("w") as history_file:
        for result in results:
            history_file.write(json.dumps(result) + "\n")

    return summary_path, history_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the training sweep from the playground notebook.",
    )
    parser.add_argument("--num-donuts", type=int, default=1000)
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument("--k-cycle", type=int, default=10)
    parser.add_argument(
        "--graph-dir",
        type=Path,
        default=None,
        help="Folder containing saved graph `.pt` files to concatenate.",
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./results_grip"),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("./grip_run/"),
        help="Folder where trained model checkpoints will be saved.",
    )
    parser.add_argument(
        "--generator",
        type=str,
        choices=["trip", "grip"],
        default="grip",
        help="Which data generator to use: `trip` (default) or `grip`.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_edge_index, test_edge_index = split_graph_warehouse(graph_dir=args.graph_dir,
                                                              num_donuts=args.num_donuts,
                                                              k_cycle=args.k_cycle,
                                                              width=args.width)

    results: list[dict[str, object]] = []
    # for model_name in ["GCN", "GCN2", "GIN", "ADGN", "GraphCon", "SWAN", "PHDGN"]:
    for model_name in ["GCN"]:
        for residual in [True]:
            for k_problem in [9]:
                for dist_name, sampler_and_function in [("normal", TRIP_DISTRIBUTIONS["normal"])]:
                    for n_layers in [1,2,3,4,5,6,7,8,9]:
                        print(f"Running {model_name} | k={k_problem} | dist={dist_name} | layers={n_layers} | residual={residual}")
                        trial_results = []
                        for trial in range(1, args.repeats + 1):
                            trial_result = run_experiment(
                                model_name=model_name,
                                k_problem=k_problem,
                                n_layers=n_layers,
                                train_edge_index=train_edge_index,
                                test_edge_index=test_edge_index,
                                hidden_dim=args.hidden_dim,
                                lr=args.lr,
                                epochs=args.epochs,
                                trial=trial,
                                sampler_and_function=sampler_and_function,
                                distribution_name=dist_name,
                                model_dir=args.model_dir,
                                generator=args.generator,
                                residual=residual,
                            )
                            trial_results.append(trial_result)

                        result = summarize_trials(trial_results)
                        results.append(result)
                        print(
                            f"{model_name} | k={k_problem} | dist={dist_name} | layers={n_layers} | residual={residual} | "
                            f"final_loss={result['final_loss_mean']:.6f} ± {result['final_loss_stdev']:.6f} | "
                            f"final_mse={result['final_mse_mean']:.6f} ± {result['final_mse_stdev']:.6f}"
                        )

    summary_path, history_path = write_results(results, args.output_dir)
    print(f"Saved summary to {summary_path}")
    print(f"Saved full loss histories to {history_path}")


if __name__ == "__main__":
    main()

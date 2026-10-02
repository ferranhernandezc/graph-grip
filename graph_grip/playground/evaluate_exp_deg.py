import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import torch

from graph_grip.playground.run_training_sweep import load_trained_model, _load_edge_index, donut_warehouse
from graph_grip.playground.trip_distributions import TRIP_DISTRIBUTIONS
from graph_grip.trip import generate_trip
from graph_grip.grip import generate_grip

def evaluate_models(models_dir: str, graphs_dir: str, output_file: str, on_the_fly_cycles: bool = False, cycle_size: int = 30, generator: str = "trip"):
    models_path = Path(models_dir)
    
    if on_the_fly_cycles:
        # Generate 100 cycles of the same size
        graph_data = [{"name": f"cycle_k{cycle_size}_{i}.pt", "edge_index": donut_warehouse(num_donuts=1, width=1, k_cycle=cycle_size).to(torch.int64)} for i in range(100)]
    else:
        graphs_path = Path(graphs_dir)
        graph_files = sorted(graphs_path.glob("*.pt"))
        graph_data = [{"name": f.name, "path": f} for f in graph_files]
    
    model_files = sorted(models_path.glob("*.pt"))
    
    results = []
    
    for model_path in model_files:
        print(f"Evaluating model: {model_path.name}")
        checkpoint = torch.load(model_path, map_location="cpu")
        model = load_trained_model(model_path)
        model.eval()
        
        k_problem = checkpoint["k_problem"]
        distribution_name = checkpoint.get("distribution", "normal")
        sampler_and_function = TRIP_DISTRIBUTIONS.get(distribution_name)
        
        for g_data in graph_data:
            if on_the_fly_cycles:
                edge_index = g_data["edge_index"]
            else:
                edge_index = _load_edge_index(g_data["path"])
                
            num_nodes = int(edge_index.max().item()) + 1 if edge_index.numel() > 0 else 0

            # Use the specified generator (trip or grip) to create x,y for evaluation
            if generator == "trip":
                x, y = generate_trip(
                    nodes=list(range(num_nodes)),
                    edge_index=edge_index,
                    k_range=k_problem,
                    sampler_and_function=sampler_and_function,
                )
            else:
                final_comb = lambda y: torch.sum(y, axis=1)**(1/3)
                x, y = generate_grip(
                    nodes=list(range(num_nodes)),
                    edge_index=edge_index,
                    x_dimensions_to_ranges=list(range(1, k_problem+1)),
                    y_dimensions_to_ranges=list(range(1, k_problem+1)),
                    samplers_and_functions=sampler_and_function,
                    final_combination=final_comb
                )
            
            with torch.no_grad():
                pred = model(x, edge_index)
                
            errors = ((pred - y) ** 2).mean(dim=1).tolist() # MSE per node
            
            results.append({
                "model_file": model_path.name,
                "graph_file": g_data["name"],
                "model_name": checkpoint.get("model_name"),
                "k_problem": k_problem,
                "distribution": distribution_name,
                "mean_error": sum(errors)/len(errors) if errors else 0,
                "node_errors": errors
            })
            
    with open(output_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
            
    print(f"Evaluation complete. Results saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained exp_deg models on expected degree graphs.")
    parser.add_argument("--models_dir", type=str, default="models_saved", help="Directory where models are saved")
    parser.add_argument("--graphs_dir", type=str, default="exp_deg_graphs", help="Directory containing the graph .pt files")
    parser.add_argument("--output_file", type=str, default="results_exp_deg.jsonl", help="File to save results")
    parser.add_argument("--on_the_fly_cycles", action="store_true", help="Generate 100 cycle graphs with donut_warehouse dynamically instead of loading from dir")
    parser.add_argument("--cycle_size", type=int, default=10, help="Size of the cycle graph to generate")
    parser.add_argument(
        "--generator",
        type=str,
        choices=["trip", "grip"],
        default="trip",
        help="Which data generator to use for evaluation: `trip` (default) or `grip`.",
    )
    args = parser.parse_args()
    
    evaluate_models(args.models_dir, args.graphs_dir, args.output_file, args.on_the_fly_cycles, args.cycle_size, generator=args.generator)

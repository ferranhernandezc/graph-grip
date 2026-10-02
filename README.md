# grip
Generate GRIP problems (Graph GRIP). This repository contains code to generate,
process and evaluate GRIP-style graph problems used in our experiments.

Contents
	- `generate_graph_data.py` — utilities to generate graph datasets.
	- `graph_grip/` — package source (data processing, target computation, features, GRIP sampling).
	- `graph_grip/playground/` — example scripts, pre-generated graphs, training and evaluation helpers.
	- `tests/` — unit tests used to validate functionality.

Reproducibility guide
---------------------

This README explains how to set up a development environment, run tests,
and reproduce basic data generation and experiment steps.

Requirements
	- macOS / Linux / Windows with Python 3.10+ (the repo uses modern Python features).
	- `git` for cloning (if relevant).

Recommended quick setup
1. Create and activate a virtual environment (zsh example):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install the package in editable mode and all required dependencies:

```bash
# from the project root
pip install -e .
```

Note: dependencies are declared in `pyproject.toml`. If you use Poetry or another tool,
follow that tool's install flow.

Running unit tests
------------------

Run the test suite to validate your environment:

```bash
pytest -q
```

This runs the unit tests in `tests/` which exercise core components such as
graph generation, feature sampling, and target computation.

Data and example graphs
-----------------------

Graphs are not tracked in git (see `.gitignore`), so you need to generate or supply them locally.
The scripts below accept a graph directory path; you can point them to any folder of `.pt` graphs.

Generating graphs
-----------------

A script `generate_graph_data.py` exists at the repository root to generate graphs used in experiments.
The script accepts options for output directory and generation parameters — call with `--help` to see available flags:

```bash
python generate_graph_data.py --help
```

If you prefer to generate graphs programmatically, inspect `graph_grip/playground/exp_deg_graphs` to
see how saved graphs are named and loaded by downstream scripts.

Computing targets and features
------------------------------

Target computation and feature extraction are implemented in `graph_grip/compute_targets.py`
and `graph_grip/sample_features.py` respectively. Typical pipeline:

1. Generate or load a graph (from `graph_grip/playground/exp_deg_graphs`).
2. Sample node features with `graph_grip.sample_features.sample_features`.
3. Compute distance-based targets with `graph_grip.compute_targets.aggregate_ranges_in_dimensions`.

Most functions are importable from the `graph_grip` package and callable from small Python scripts or notebooks.

Core TRIP/GRIP generators
-------------------------

- `graph_grip.grip.generate_grip`: the main GRIP generator. It samples node features (`x`) from user-provided
	distributions, aggregates them over graph neighborhoods at specified hop ranges, and returns `(x, y)` where
	`y` is either the raw aggregated targets or a user-specified post-processing of them.
- `graph_grip.trip.generate_trip`: a thin wrapper around `generate_grip` that uses a single hop range `k_range`
	for both features and targets, producing the classic TRIP setup.

Example: TRIP (single hop range)

```bash
python - <<'PY'
import torch
from torch.distributions import Normal
from graph_grip.trip import generate_trip

# Simple path graph with 5 nodes
edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

x, y = generate_trip(
		nodes=list(range(5)),
		edge_index=edge_index,
		k_range=2,
		sampler_and_function=(Normal(0, 1), torch.mean),
)

print("x", x.shape, "y", y.shape)
PY
```

Example: GRIP (multiple hop ranges)

```bash
python - <<'PY'
import torch
from torch.distributions import Cauchy
from graph_grip.grip import generate_grip

edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

x, y = generate_grip(
		nodes=list(range(5)),
		edge_index=edge_index,
		x_dimensions_to_ranges=[1, 2],
		y_dimensions_to_ranges=[1, 2],
		samplers_and_functions=[
				(Cauchy(0, 1), torch.mean),
				(Cauchy(0, 1), torch.mean),
		],
)

print("x", x.shape, "y", y.shape)
PY
```

Example: small reproduction pipeline (high-level)

```bash
# activate env first
python - <<'PY'
from graph_grip import compute_targets, sample_features
import torch
from torch.distributions import Normal

# load a saved graph bundle (example path)
graph = torch.load(
	"graph_grip/playground/your_graph.pt"
)
edge_index = graph["edge_index"]
num_nodes = graph["num_nodes"]

# sample 2D node features from a Normal distribution
x = sample_features.sample_features(
	n_nodes=num_nodes,
	d_x=2,
	samplers=Cauchy(loc=0.0, scale=1.0),
)

# aggregate features at distances 1 and 2 from each node
aggregations = [torch.mean, torch.mean]
y_hat = compute_targets.aggregate_ranges_in_dimensions(
	x=x,
	edge_index=edge_index,
	aggregation_functions_per_x_dimension=aggregations,
	x_dimensions_to_ranges=[1, 2],
	y_dimensions_to_ranges=[1, 2],
)

print("features", x.shape, "targets", y_hat.shape)
PY
```

Script explanations
-------------------

- `generate_graph_data.py`: CLI to generate random graphs (expected-degree or Watts–Strogatz), compute summary
	statistics/entropies, and optionally save `.pt` bundles with `edge_index` and metadata. Use `--output_dir` to choose
	where graphs are written.
- `graph_grip/playground/run_training_sweep.py`: trains a specified GNN model on TRIP/GRIP targets generated from
	a train/test split of a graph warehouse. It can load `.pt` graphs from a directory or generate donut cycles
	on the fly when no directory is provided.
- `graph_grip/playground/evaluate_exp_deg.py`: evaluates saved models on a directory of `.pt` graphs (or on
	on-the-fly cycle graphs) and writes a JSONL file with per-node MSE errors.
- `graph_grip/playground/analyze_errors.py`: loads the JSONL output from `evaluate_exp_deg.py`, attaches the
	corresponding graphs, computes per-node curvature correlations, and optionally estimates long-range metrics.
- `apply_sdrf.py`: CLI that applies the SDRF transform to every `.pt` graph in a folder and writes transformed
	graphs to a new output directory.

Reproducing published experiments
--------------------------------

1. Install dependencies and activate the venv.
2. Generate graphs locally (see `generate_graph_data.py`) or point the scripts to your own `.pt` graph directory.
3. Run the training/evaluation script(s) you need; set paths and parameters explicitly in the script or via CLI where
	supported.

If you need to reproduce exact random seeds and splits used in a paper, search for seed constants in the
`playground/` scripts or set your own via the script CLI (many scripts accept a `--seed` argument).

Development notes
-----------------

- The package namespace is `graph_grip` — import modules as `from graph_grip import grip, compute_targets, sample_features`.
- Tests are in `tests/` and are small; use them to validate behavior after modifying code.
- Example experiments and helper code live under `graph_grip/playground/`.

Troubleshooting
---------------

- If imports fail, ensure the virtualenv is active and you ran `pip install -e .`.
- If tests fail, run a single test to inspect failures (e.g. `pytest tests/test_utils.py::test_some_test -q`).
- If a script needs large-memory GPU resources, check whether the environment has CUDA available and adjust device flags accordingly.

Contact & citation
------------------

For questions about reproducing experiments, open an issue or contact the repository owner.

License
-------

This project is distributed under the terms found in the `LICENSE` file.

Acknowledgements
----------------

This README was added to help reproducibility and provide quick pointers to dataset locations and experiment scripts inside this repository.


import os
import glob
import argparse
import torch
from tqdm import tqdm

from graph_grip.playground.sdrf_transform import sdrf

def main():
    parser = argparse.ArgumentParser(description="Apply SDRF transform to a folder of PyG graphs")
    parser.add_argument("--input_dir", type=str, required=True, help="Input directory containing .pt files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory to save transformed graphs")
    parser.add_argument("--loops", type=int, default=10, help="Maximum number of SDRF loops")
    parser.add_argument("--remove_edges", action="store_true", help="Whether to remove edges during SDRF")
    parser.add_argument("--removal_bound", type=float, default=0.5, help="Removal bound for SDRF")
    parser.add_argument("--tau", type=float, default=1.0, help="Tau parameter for SDRF")
    parser.add_argument("--is_undirected", action="store_true", help="Treat the graph as undirected")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    pt_files = glob.glob(os.path.join(args.input_dir, "*.pt"))
    print(f"Found {len(pt_files)} graphs to process in '{args.input_dir}'.")
    
    for file_path in tqdm(pt_files, desc="Processing graphs"):
        filename = os.path.basename(file_path)
        out_path = os.path.join(args.output_dir, filename)
        
        # Load graph
        data = torch.load(file_path, map_location="cpu", weights_only=False)
        
        # Apply SDRF
        try:
            altered_data = sdrf(
                data, 
                loops=args.loops, 
                remove_edges=args.remove_edges, 
                removal_bound=args.removal_bound,
                tau=args.tau,
                is_undirected=args.is_undirected
            )
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            continue
            
        # Clone to preserve nodes, features, and indexing
        new_data = data.clone()
        new_data.edge_index = altered_data.edge_index
        
        # Strip edge attributes/weights just in case, as their dimensions would now mismatch
        if hasattr(new_data, 'edge_attr'):
            new_data.edge_attr = None
        if hasattr(new_data, 'edge_weight'):
            new_data.edge_weight = None

        # Save
        torch.save(new_data, out_path)
        
    print(f"Finished processing. Transformed graphs saved to '{args.output_dir}'.")

if __name__ == "__main__":
    main()

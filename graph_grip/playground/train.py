import torch
import torch.nn.functional as F


def train(model: torch.nn.Module,
          x: torch.Tensor,
          y: torch.Tensor,
          edge_index: torch.Tensor,
          lr: float,
          epoch: int,
          train_mask: torch.Tensor,
          grad_clip_norm: float = 1.0,
) -> tuple[torch.nn.Module, list[float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    losses = []
    best_state_dict = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_loss = float("inf")
    for i in range(epoch):
        optimizer.zero_grad()
        out = model(x,edge_index)
        loss = F.mse_loss(out[train_mask], y[train_mask])
        if not torch.isfinite(loss):
            model.load_state_dict(best_state_dict)
            losses.append(float("inf"))
            print(f"Epoch {i}/{epoch} | Loss became non-finite; restoring last finite model state.")
            break
        losses.append(loss.item())
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state_dict = {key: value.detach().clone() for key, value in model.state_dict().items()}
        loss.backward()
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()
    model.load_state_dict(best_state_dict)
    return model, losses

def evaluate(model: torch.nn.Module,
          x: torch.Tensor,
          y: torch.Tensor,
          edge_index: torch.Tensor,
          eval_mask: torch.Tensor) -> float:
    model.eval()
    pred = model(x, edge_index)
    return torch.mean((pred[eval_mask] - y[eval_mask])**2).item()

                

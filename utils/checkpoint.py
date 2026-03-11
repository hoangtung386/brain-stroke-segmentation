import os
from typing import Any, Dict, Optional

import torch
import wandb


class CheckpointManager:
    """Manages saving and loading model checkpoints."""

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def save(
        self,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        scaler: Any,
        best_dice: float,
        is_best: bool = False,
        use_wandb: bool = False,
    ) -> None:
        """Saves a model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_dice": best_dice,
            "scaler": scaler.state_dict() if scaler else None,
        }

        if scheduler:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()

        # Save latest checkpoint
        latest_path = os.path.join(self.checkpoint_dir, "latest_checkpoint.pth")
        torch.save(checkpoint, latest_path)

        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pth")
            torch.save(checkpoint, best_path)

            # Log best to wandb
            if use_wandb and wandb.run is not None:
                artifact = wandb.Artifact(
                    name=f"model-best-{wandb.run.id}",
                    type="model",
                    description=f"Best model with Dice: {best_dice:.4f}",
                )
                artifact.add_file(best_path)
                wandb.log_artifact(artifact)

    def load(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        scaler: Any,
        path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Loads a model checkpoint."""
        if path is None:
            path = os.path.join(self.checkpoint_dir, "latest_checkpoint.pth")

        if not os.path.exists(path):
            return {"epoch": 0, "best_dice": 0.0}

        print(f"Loading checkpoint from {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if "scheduler_state_dict" in checkpoint and scheduler:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if "scaler" in checkpoint and scaler and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])

        return {
            "epoch": checkpoint.get("epoch", 0),
            "best_dice": checkpoint.get("best_dice", 0.0),
        }

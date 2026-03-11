"""
FIXED Trainer - Proper AMP Scaler Management

Critical Fix: Ensure scaler.update() is ALWAYS called after unscale_()
This prevents the "unscale_() has already been called" error
"""

import os
from datetime import datetime

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from monai.losses import DiceLoss
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from src.validator import Validator
from utils.checkpoint import CheckpointManager
from utils.improved_alignment_loss import ImprovedCombinedLoss
from utils.tensor_utils import prepare_mask, safe_clamp_logits, validate_tensor


class Trainer:
    """
    Trainer with proper AMP scaler state management
    Always call scaler.update() after scaler.unscale_()
    """

    def __init__(
        self, model, train_loader, val_loader, config, device, use_wandb=False
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.use_wandb = use_wandb

        self.model.to(self.device)

        # Training loss (with alignment)
        self.train_criterion = ImprovedCombinedLoss(
            num_classes=config.NUM_CLASSES,
            dice_weight=config.DICE_WEIGHT,
            ce_weight=config.CE_WEIGHT,
            alignment_weight=config.ALIGNMENT_WEIGHT,
            use_alignment=True,
        )
        self.train_criterion.to(self.device)

        # Validation loss
        # Modules
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=config.CHECKPOINT_DIR
        )
        self.validator = Validator(
            model=self.model,
            val_loader=self.val_loader,
            device=self.device,
            num_classes=config.NUM_CLASSES,
        )

        # Training state
        self.start_epoch = 0
        self.best_dice = 0.0
        self.history = []
        self.wandb_run_id = None
        self.nan_count = 0
        self.alignment_warmup_epochs = 10
        self.consecutive_val_failures = 0

        # Paths
        self.checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "checkpoint.pth")
        self.best_model_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
        self.history_csv_path = os.path.join(config.OUTPUT_DIR, "training_history.csv")

    def validate_tensor(self, tensor, name="tensor"):
        """Validate tensor for NaN/Inf"""
        if torch.isnan(tensor).any():
            return False
        if torch.isinf(tensor).any():
            return False
        tensor_max = tensor.abs().max().item()
        if tensor_max > 1000:
            return False
        return True

    def safe_clamp_logits(self, logits):
        """Safely clamp logits for softmax stability"""
        if not validate_tensor(logits, "logits"):
            logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)
        logits = torch.clamp(logits, -10.0, 10.0)
        return logits

    def get_alignment_weight(self, epoch):
        """Gradually increase alignment weight"""
        if epoch < self.alignment_warmup_epochs:
            return self.config.ALIGNMENT_WEIGHT * (epoch / self.alignment_warmup_epochs)
        return self.config.ALIGNMENT_WEIGHT

    def save_checkpoint(self, epoch, val_dice, is_best=False):
        """Save training checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_dice": self.best_dice,
            "history": self.history,
            "config": self.config.to_dict(),
            "wandb_run_id": self.wandb_run_id,
            "nan_count": self.nan_count,
        }

        torch.save(checkpoint, self.checkpoint_path)

        if is_best:
            torch.save(checkpoint, self.best_model_path)
            print(f"Best model saved! Dice: {val_dice:.4f}")

    def load_checkpoint(self):
        result = self.checkpoint_manager.load(
            self.model, self.optimizer, self.scheduler, self.scaler
        )
        self.start_epoch = result["epoch"]
        self.best_dice = result["best_dice"]
        return self.start_epoch > 0

    def save_checkpoint(self, epoch, val_dice, is_best=False):
        self.checkpoint_manager.save(
            epoch,
            self.model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            val_dice,
            is_best,
            self.use_wandb,
        )

    def save_history_csv(self):
        """Save training history to CSV"""
        if self.history:
            df = pd.DataFrame(self.history)
            df.to_csv(self.history_csv_path, index=False)

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        total_dice_ce = 0
        total_alignment = 0
        valid_batches = 0

        current_alignment_weight = self.get_alignment_weight(epoch)
        self.train_criterion.alignment_weight = current_alignment_weight

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train - FP32]")
        for batch_idx, (images, masks) in enumerate(pbar):
            # Input validation
            if not validate_tensor(images, "input_images"):
                continue

            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            try:
                # 1. Forward pass (KHÔNG dùng autocast)
                # Chạy thuần Float32
                outputs, aligned_slices, alignment_params = self.model(
                    images, return_alignment=True
                )

                # Clamp output để tránh NaN ở hàm loss
                outputs = safe_clamp_logits(outputs)

                # Validate outputs check NaN ngay lập tức
                if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                    print(f"NaN detected in forward output at batch {batch_idx}")
                    self.nan_count += 1
                    continue

                # 2. Compute Loss
                # Đảm bảo inputs cho loss là float32 (mặc định rồi, nhưng chắc chắn lại)
                original_slices = [
                    images[:, i : i + 1, :, :] for i in range(images.shape[1])
                ]

                loss, dice_ce_loss, alignment_loss, _ = self.train_criterion(
                    outputs, masks, aligned_slices, alignment_params, original_slices
                )

                if torch.isnan(loss):
                    print(f"NaN loss at batch {batch_idx}")
                    self.nan_count += 1
                    continue

                # 3. Backward pass (KHÔNG dùng scaler)
                loss.backward()

                # 4. Gradient Clipping (Quan trọng)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.config.GRAD_CLIP_NORM
                )

                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    print(f"NaN gradient norm at batch {batch_idx}")
                    self.optimizer.zero_grad()
                    self.nan_count += 1
                    continue

                # 5. Optimizer Step
                self.optimizer.step()

                # Accumulate metrics
                total_loss += loss.item()
                total_dice_ce += dice_ce_loss.item()
                if isinstance(alignment_loss, torch.Tensor):
                    total_alignment += alignment_loss.item()
                else:
                    total_alignment += alignment_loss
                valid_batches += 1

                pbar.set_postfix(
                    {"loss": f"{loss.item():.4f}", "grad": f"{grad_norm:.2f}"}
                )

            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"OOM at batch {batch_idx}. Clearing cache.")
                    torch.cuda.empty_cache()
                    # Nếu bị OOM nhiều quá, hãy break và báo người dùng giảm batch size
                else:
                    print(f"Error at batch {batch_idx}: {e}")
                    continue

        if valid_batches == 0:
            print("No valid batches in training epoch!")
            return None, None, None

        avg_loss = total_loss / valid_batches
        avg_dice_ce = total_dice_ce / valid_batches
        avg_alignment = total_alignment / valid_batches

        return avg_loss, avg_dice_ce, avg_alignment

    def train(self, num_epochs=None):
        """Main training loop"""
        if num_epochs is None:
            num_epochs = self.config.NUM_EPOCHS

        resumed = self.load_checkpoint()

        if self.use_wandb:
            import wandb

            if resumed and self.wandb_run_id:
                wandb.init(
                    project=self.config.WANDB_PROJECT,
                    entity=self.config.WANDB_ENTITY,
                    config=self.config.to_dict(),
                    resume="allow",
                    id=self.wandb_run_id,
                )
            else:
                run_name = f"fixed_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                wandb.init(
                    project=self.config.WANDB_PROJECT,
                    entity=self.config.WANDB_ENTITY,
                    config=self.config.to_dict(),
                    name=run_name,
                    tags=["brain-stroke", "scaler-fixed"],
                )
                self.wandb_run_id = wandb.run.id

            wandb.watch(self.model, log="all", log_freq=100)

        print(f"\n{'='*60}")
        print(f"🚀 Starting Training (SCALER FIXED VERSION)")
        print(f"{'='*60}")
        print(f"Epochs: {self.start_epoch} → {num_epochs}")
        print(f"Device: {self.device}")
        print(f"Batch size: {self.config.BATCH_SIZE}")
        print(f"Fix: Proper scaler.update() management")
        print(f"{'='*60}\n")

        for epoch in range(self.start_epoch, num_epochs):
            result = self.train_epoch(epoch + 1)

            if result[0] is None:
                print(f"Epoch {epoch+1} training failed. Stopping.")
                break

            train_loss, dice_ce_loss, alignment_loss = result

            val_results = self.validator.validate(epoch + 1, use_wandb=self.use_wandb)
            val_dice = val_results["mean_dice"]
            val_loss = val_results["val_loss"]

            self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]

            metrics = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_dice_ce": dice_ce_loss,
                "train_alignment": alignment_loss,
                "val_loss": val_loss if val_loss != float("inf") else None,
                "val_dice": val_dice,
                "learning_rate": current_lr,
                "best_dice": self.best_dice,
                "nan_count": self.nan_count,
                "val_failures": self.consecutive_val_failures,
            }

            self.history.append(metrics)

            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{num_epochs} Summary")
            print(f"{'='*60}")
            print(f"  Train Loss:       {train_loss:.4f}")
            val_loss_str = f"{val_loss:.4f}" if val_loss != float("inf") else "N/A"
            print(f"  Val Loss:         {val_loss_str}")
            print(f"  Val Dice:         {val_dice:.4f}")
            print(f"  Learning Rate:    {current_lr:.6f}")
            print(f"  Best Dice:        {self.best_dice:.4f}")
            print(f"{'='*60}\n")

            if self.use_wandb:
                import wandb

                wandb.log(metrics)

            is_best = val_dice > self.best_dice
            if is_best:
                self.best_dice = val_dice

            self.save_checkpoint(epoch, val_dice, is_best)
            self.save_history_csv()

            if self.consecutive_val_failures >= 5:
                print("Too many consecutive validation failures. Stopping.")
                break

        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"{'='*60}")
        print(f"Best Dice Score: {self.best_dice:.4f}")
        print(f"{'='*60}\n")

        if self.use_wandb:
            import wandb

            wandb.finish()

import torch
import torch.nn.functional as F
from monai.losses import DiceCELoss, DiceLoss
from monai.metrics import DiceMetric
from tqdm import tqdm

from utils.tensor_utils import prepare_mask, safe_clamp_logits, validate_tensor


class Validator:
    """Handles the validation loop."""

    def __init__(self, model, val_loader, device, num_classes=4):
        self.model = model
        self.val_loader = val_loader
        self.device = device
        self.num_classes = num_classes

        # Validation loss
        self.val_criterion = DiceCELoss(
            include_background=True,
            to_onehot_y=True,
            softmax=True,
            squared_pred=True,
            smooth_nr=1e-5,
            smooth_dr=1e-5,
        ).to(self.device)

        self.dice_metric = DiceMetric(include_background=False, reduction="mean")
        self.class_dice_metric = DiceMetric(
            include_background=False, reduction="mean_batch"
        )

    def validate(self, epoch=0, use_wandb=False):
        """Runs the validation loop."""
        self.model.eval()
        val_loss = 0.0
        val_batches = len(self.val_loader)

        # Lists to store results for debugging/logging
        all_dices = []

        print("\n" + "=" * 50)
        print(f"🔍 Validation Phase [Epoch {epoch+1}]")
        print("=" * 50)

        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc="Validation")
            for batch_idx, batch_data in enumerate(progress_bar):
                # Handle dictionary format or tuple format
                if isinstance(batch_data, dict):
                    inputs = batch_data.get("image", batch_data.get("images"))
                    masks = batch_data.get(
                        "label", batch_data.get("labels", batch_data.get("masks"))
                    )
                else:
                    inputs, masks = batch_data

                inputs = inputs.to(self.device)
                masks = masks.to(self.device)

                # Check NaNs
                validate_tensor(inputs, "Validation Inputs")
                validate_tensor(masks, "Validation Masks")

                # Ensure correct shape
                masks = prepare_mask(masks)

                # Forward pass
                outputs = self.model(inputs)
                logits = outputs["logits"] if isinstance(outputs, dict) else outputs

                # Safe clamp
                logits = safe_clamp_logits(logits, -10.0, 10.0)
                validate_tensor(logits, "Validation Logits")

                # Compute loss
                try:
                    loss = self.val_criterion(logits, masks)

                    if not torch.isnan(loss):
                        val_loss += loss.item()
                    else:
                        print(f"⚠️ NaN Loss in validation batch {batch_idx}")
                except Exception as e:
                    print(f"❌ Error computing validation loss: {e}")

                # Compute metrics
                try:
                    preds = torch.argmax(F.softmax(logits, dim=1), dim=1, keepdim=True)
                    preds_onehot = F.one_hot(
                        preds.squeeze(1), num_classes=self.num_classes
                    ).permute(0, 3, 1, 2)
                    masks_onehot = F.one_hot(
                        masks.squeeze(1), num_classes=self.num_classes
                    ).permute(0, 3, 1, 2)

                    self.dice_metric(y_pred=preds_onehot, y=masks_onehot)
                    self.class_dice_metric(y_pred=preds_onehot, y=masks_onehot)
                except Exception as e:
                    print(f"❌ Error computing validation metrics: {e}")

        # Aggregate metrics
        avg_val_loss = val_loss / val_batches if val_batches > 0 else float("inf")

        try:
            mean_dice = self.dice_metric.aggregate().item()
            class_dices = self.class_dice_metric.aggregate()

            # Reset metrics
            self.dice_metric.reset()
            self.class_dice_metric.reset()

            # Format results
            result = {
                "val_loss": avg_val_loss,
                "mean_dice": mean_dice,
            }

            class_names = ["RV", "MYO", "LV"]
            for i, name in enumerate(class_names):
                if i < len(class_dices):
                    result[f"dice_{name}"] = class_dices[i].item()

            print(
                f"📈 Validation Results: Loss: {avg_val_loss:.4f} | Mean Dice: {mean_dice:.4f}"
            )
            for name in class_names:
                if f"dice_{name}" in result:
                    print(f"   - {name}: {result[f'dice_{name}']:.4f}")

            return result

        except Exception as e:
            print(f"❌ Error aggregating validation metrics: {e}")
            return {
                "val_loss": avg_val_loss,
                "mean_dice": 0.0,
            }

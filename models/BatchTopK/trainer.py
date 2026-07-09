from dataclasses import dataclass
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import SAEDatasetPairs

try:
    from .BatchTopKSAE import BatchTopKSAE
    from ..checkpointing import build_training_checkpoint
except ImportError:
    from models.BatchTopK.BatchTopKSAE import BatchTopKSAE
    from models.checkpointing import build_training_checkpoint


@dataclass
class BatchTopKSAETrainingConfig:
    input_dim: int = 100
    hidden_dim: int = 500
    batch_size: int = 64
    learning_rate: float = 1e-3
    num_epochs: int = 150
    k: int = 16
    l1_coeff: float = 0.0
    top_k_aux: int = 512
    aux_penalty: float = 1 / 32
    n_batches_to_dead: int = 5
    max_grad_norm: float = 100000.0
    input_unit_norm: bool = False
    seed: int | None = None
    device: str = "cpu"
    drop_last: bool = True


class BatchTopKSAETrainer:

    def __init__(self, config=None):
        self.config = config or BatchTopKSAETrainingConfig()
        self.model = BatchTopKSAE(
            input_dim=self.config.input_dim,
            hidden_dim=self.config.hidden_dim,
            k=self.config.k,
            l1_coeff=self.config.l1_coeff,
            top_k_aux=self.config.top_k_aux,
            aux_penalty=self.config.aux_penalty,
            n_batches_to_dead=self.config.n_batches_to_dead,
            seed=self.config.seed,
            input_unit_norm=self.config.input_unit_norm,
        ).to(self.config.device)
        self.history = []

    @staticmethod
    def _l0_stats(hidden_acts):
        active_counts = (hidden_acts > 0).sum(dim=1).float()
        return {
            "l0_promedio": active_counts.mean().item(),
            "l0_min": active_counts.min().item(),
            "l0_max": active_counts.max().item(),
        }

    def train(self, dataset_path, checkpoint_path):
        dataset = SAEDatasetPairs(dataset_path)
        train_loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=self.config.drop_last,
        )

        optimizer = optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.model.train()
        self.history = []

        for epoch in range(self.config.num_epochs):
            epoch_loss = 0.0
            epoch_l2_loss = 0.0
            epoch_l1_loss = 0.0
            epoch_aux_loss = 0.0
            epoch_l1_norm = 0.0
            epoch_l0_sum = 0.0
            epoch_l0_min = None
            epoch_l0_max = None
            epoch_dead_features = 0
            n_batches = 0

            for data, _ in train_loader:
                data = data.to(self.config.device)
                output = self.model.loss_dict(data, update_dead=True)
                hidden_acts = output["feature_acts"]
                loss = output["loss"]

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.model.make_decoder_weights_and_grad_unit_norm()
                optimizer.step()
                self.model.normalize_decoder_weights()

                stats = self._l0_stats(hidden_acts)
                epoch_loss += loss.item()
                epoch_l2_loss += output["l2_loss"].item()
                epoch_l1_loss += output["l1_loss"].item()
                epoch_aux_loss += output["aux_loss"].item()
                epoch_l1_norm += output["l1_norm"].item()
                epoch_l0_sum += stats["l0_promedio"]
                epoch_l0_min = stats["l0_min"] if epoch_l0_min is None else min(epoch_l0_min, stats["l0_min"])
                epoch_l0_max = stats["l0_max"] if epoch_l0_max is None else max(epoch_l0_max, stats["l0_max"])
                epoch_dead_features = int(output["num_dead_features"].item())
                n_batches += 1

            if n_batches == 0:
                raise ValueError("No hubo batches de entrenamiento. Revisa batch_size y drop_last.")

            avg_loss = epoch_loss / max(1, n_batches)
            avg_l2_loss = epoch_l2_loss / max(1, n_batches)
            avg_l1_loss = epoch_l1_loss / max(1, n_batches)
            avg_aux_loss = epoch_aux_loss / max(1, n_batches)
            avg_l1_norm = epoch_l1_norm / max(1, n_batches)
            avg_l0 = epoch_l0_sum / max(1, n_batches)
            epoch_record = {
                "epoch": epoch + 1,
                "loss": avg_loss,
                "l2_loss": avg_l2_loss,
                "l1_loss": avg_l1_loss,
                "aux_loss": avg_aux_loss,
                "l1_norm": avg_l1_norm,
                "l0_promedio": avg_l0,
                "l0_min": 0.0 if epoch_l0_min is None else epoch_l0_min,
                "l0_max": 0.0 if epoch_l0_max is None else epoch_l0_max,
                "num_dead_features": epoch_dead_features,
            }
            self.history.append(epoch_record)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(
                    f"Epoch {epoch + 1:03d}/{self.config.num_epochs} | "
                    f"L2={epoch_record['l2_loss']:.6f} | "
                    f"dead={epoch_record['num_dead_features']} | "
                    f"l0_avg={avg_l0:.2f} | "
                    f"l0_min={epoch_record['l0_min']:.0f} | "
                    f"l0_max={epoch_record['l0_max']:.0f}"
                )

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            build_training_checkpoint(
                model=self.model,
                config=self.config,
                history=self.history,
                model_type="batch_topk_sae",
                trainer_type="BatchTopKSAETrainer",
            ),
            checkpoint_path,
        )
        return {
            "checkpoint_path": str(checkpoint_path),
            "history": self.history,
        }

    def save_plot(self, output_path):
        import matplotlib.pyplot as plt

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        losses = [item["loss"] for item in self.history]

        plt.figure(figsize=(10, 6))
        plt.plot(losses, linewidth=2)
        plt.title("BatchTopK SAE Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.show()

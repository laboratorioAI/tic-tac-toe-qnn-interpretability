from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

try:
    from .config import MatryoshkaSAETrainingConfig
    from .models import MatryoshkaBatchTopKSAE
    from ..checkpointing import build_training_checkpoint
except ImportError:
    from models.Matryoshka.config import MatryoshkaSAETrainingConfig
    from models.Matryoshka.models import MatryoshkaBatchTopKSAE
    from models.checkpointing import build_training_checkpoint

from dataset import SAEDatasetPairs


class MatryoshkaSAETrainer:
    """Entrena MatryoshkaBatchTopKSAE con perdida multi-escala."""

    def __init__(self, config: MatryoshkaSAETrainingConfig | None = None):
        self.config = config or MatryoshkaSAETrainingConfig()
        self.model = MatryoshkaBatchTopKSAE(
            input_dim=self.config.input_dim,
            hidden_dim=self.config.hidden_dim,
            nested_sizes=self.config.nested_sizes,
            k=self.config.k,
            top_k_aux=self.config.top_k_aux,
            n_batches_to_dead=self.config.n_batches_to_dead,
            seed=self.config.seed,
            input_unit_norm=self.config.input_unit_norm,
        ).to(self.config.device)
        self.history: list[dict[str, float | int]] = []

    @staticmethod
    def _l0_stats(feature_acts: torch.Tensor) -> dict[str, float]:
        active_counts = (feature_acts > 0).sum(dim=1).float()
        return {
            "l0_avg": active_counts.mean().item(),
            "l0_min": active_counts.min().item(),
            "l0_max": active_counts.max().item(),
        }

    def _mse_by_size(
        self,
        reconstructions: dict[int, torch.Tensor],
        data: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        return {
            size: F.mse_loss(reconstruction, data)
            for size, reconstruction in reconstructions.items()
        }

    def train(self, dataset_path: str | Path, checkpoint_path: str | Path) -> dict[str, Any]:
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
            epoch_reconstruction_loss = 0.0
            epoch_aux_loss = 0.0
            epoch_aux_penalty_loss = 0.0
            epoch_l0_sum = 0.0
            epoch_l0_min: float | None = None
            epoch_l0_max: float | None = None
            epoch_mse_by_size = {size: 0.0 for size in self.config.nested_sizes}
            epoch_dead_features = 0
            n_batches = 0

            for data, _ in train_loader:
                data = data.to(self.config.device)
                output = self.model(data, update_dead=True)
                reconstructions = output["reconstructions"]
                feature_acts = output["feature_acts"]
                aux_loss = output["aux_loss"]

                if not isinstance(reconstructions, dict):
                    raise TypeError("El modelo debe devolver un dict de reconstrucciones.")
                if not isinstance(feature_acts, torch.Tensor):
                    raise TypeError("feature_acts debe ser un torch.Tensor.")
                if not isinstance(aux_loss, torch.Tensor):
                    raise TypeError("aux_loss debe ser un torch.Tensor.")

                mse_by_size = self._mse_by_size(reconstructions, data)
                reconstruction_loss = torch.stack(list(mse_by_size.values())).sum()
                aux_penalty_loss = self.config.aux_penalty * aux_loss
                loss = reconstruction_loss + aux_penalty_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.model.make_decoder_weights_and_grad_unit_norm()
                optimizer.step()
                self.model.normalize_decoder_weights()

                stats = self._l0_stats(feature_acts)
                epoch_loss += loss.item()
                epoch_reconstruction_loss += reconstruction_loss.item()
                epoch_aux_loss += aux_loss.item()
                epoch_aux_penalty_loss += aux_penalty_loss.item()
                epoch_l0_sum += stats["l0_avg"]
                epoch_l0_min = stats["l0_min"] if epoch_l0_min is None else min(epoch_l0_min, stats["l0_min"])
                epoch_l0_max = stats["l0_max"] if epoch_l0_max is None else max(epoch_l0_max, stats["l0_max"])
                for size, mse_value in mse_by_size.items():
                    epoch_mse_by_size[size] += mse_value.item()
                epoch_dead_features = int(output["num_dead_features"].item())
                n_batches += 1

            if n_batches == 0:
                raise ValueError("No hubo batches de entrenamiento. Revisa batch_size y drop_last.")

            epoch_record: dict[str, float | int] = {
                "epoch": epoch + 1,
                "loss": epoch_loss / n_batches,
                "reconstruction_loss": epoch_reconstruction_loss / n_batches,
                "aux_loss": epoch_aux_loss / n_batches,
                "aux_penalty_loss": epoch_aux_penalty_loss / n_batches,
                "l0_avg": epoch_l0_sum / n_batches,
                "l0_min": 0.0 if epoch_l0_min is None else epoch_l0_min,
                "l0_max": 0.0 if epoch_l0_max is None else epoch_l0_max,
                "num_dead_features": epoch_dead_features,
            }
            for size in self.config.nested_sizes:
                epoch_record[f"mse_{size}"] = epoch_mse_by_size[size] / n_batches
            self.history.append(epoch_record)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                mse_summary = " | ".join(
                    f"mse_{size}={epoch_record[f'mse_{size}']:.6f}"
                    for size in self.config.nested_sizes
                )
                print(
                    f"Epoch {epoch + 1:03d}/{self.config.num_epochs} | "
                    f"loss={epoch_record['loss']:.6f} | "
                    f"{mse_summary} | "
                    f"aux={epoch_record['aux_penalty_loss']:.6f} | "
                    f"dead={epoch_record['num_dead_features']} | "
                    f"l0_avg={epoch_record['l0_avg']:.2f}"
                )

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            build_training_checkpoint(
                model=self.model,
                config=self.config,
                history=self.history,
                model_type="matryoshka_batch_topk_sae",
                trainer_type="MatryoshkaSAETrainer",
            ),
            checkpoint_path,
        )
        return {
            "checkpoint_path": str(checkpoint_path),
            "history": self.history,
        }

    def save_plot(self, output_path: str | Path) -> None:
        import matplotlib.pyplot as plt

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(10, 6))
        for size in self.config.nested_sizes:
            values = [item[f"mse_{size}"] for item in self.history]
            plt.plot(values, label=f"mse_{size}", linewidth=2)
        plt.title("Matryoshka BatchTopK SAE Reconstruction Loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.show()

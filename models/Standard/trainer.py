from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import SAEDatasetPairs

try:
    from .models import SAE
    from .p_annealing import PAnnealingScheduler
    from ..checkpointing import build_training_checkpoint
except ImportError:
    from models.Standard.models import SAE
    from models.Standard.p_annealing import PAnnealingScheduler
    from models.checkpointing import build_training_checkpoint


@dataclass
class SAETrainingConfig:
    input_dim: int = 100
    hidden_dim: int = 500
    batch_size: int = 64
    learning_rate: float = 1e-3
    num_epochs: int = 50
    sparsity_weight: float = 0.001
    device: str = "cpu"


class SAETrainer:
    """Entrena el SAE sobre activaciones QNN guardadas por SAEDatasetBuilder."""

    def __init__(self, config=None):
        self.config = config or SAETrainingConfig()
        self.model = SAE(self.config.input_dim, self.config.hidden_dim).to(self.config.device)
        self.loss_history = []
        self.mse_history = []
        self.l1_history = []

    def train(self, dataset_path, checkpoint_path):
        dataset = SAEDatasetPairs(dataset_path)
        train_loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)

        optimizer = optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.model.train()
        self.loss_history = []
        self.mse_history = []
        self.l1_history = []

        for epoch in range(self.config.num_epochs):
            epoch_loss = 0.0
            epoch_mse = 0.0
            epoch_l1 = 0.0

            for data, _ in train_loader:
                data = data.to(self.config.device)
                reconstruction, hidden_acts = self.model(data)

                loss_mse = nn.functional.mse_loss(reconstruction, data)
                loss_l1 = torch.abs(hidden_acts).sum(dim=1).mean()
                loss = loss_mse + self.config.sparsity_weight * loss_l1

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                epoch_mse += loss_mse.item()
                epoch_l1 += loss_l1.item()

            avg_loss = epoch_loss / max(1, len(train_loader))
            avg_mse = epoch_mse / max(1, len(train_loader))
            avg_l1 = epoch_l1 / max(1, len(train_loader))
            self.loss_history.append(avg_loss)
            self.mse_history.append(avg_mse)
            self.l1_history.append(avg_l1)
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(
                    f"Epoch {epoch + 1:03d}/{self.config.num_epochs} | "
                    f"Total Loss: {avg_loss:.6f} | "
                    f"L2(Rec): {avg_mse:.6f} | "
                    f"L1(Spar): {avg_l1:.4f}"
                )

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        history = {
            "loss_history": self.loss_history,
            "mse_history": self.mse_history,
            "l1_history": self.l1_history,
        }
        torch.save(
            build_training_checkpoint(
                model=self.model,
                config=self.config,
                history=history,
                model_type="standard_sae",
                trainer_type="SAETrainer",
            ),
            checkpoint_path,
        )
        return {
            "checkpoint_path": str(checkpoint_path),
            "loss_history": self.loss_history,
            "mse_history": self.mse_history,
            "l1_history": self.l1_history,
        }

    def save_plot(self, output_path):
        import matplotlib.pyplot as plt

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.plot(self.loss_history, linewidth=2)
        plt.title("SAE Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.show()


@dataclass
class PAnnealedSAETrainingConfig(SAETrainingConfig):
    p_start: float = 1.0
    p_end: float = 0.2
    warmup_steps: int = 0
    calibration_buffer_size: int = 10
    lambda_eps: float = 1e-8


class PAnnealedSAETrainer:
    """Entrena el mismo SAE base usando p-annealing solo en la funcion de perdida."""

    def __init__(self, config=None):
        self.config = config or PAnnealedSAETrainingConfig()
        self.model = SAE(self.config.input_dim, self.config.hidden_dim).to(self.config.device)
        self.loss_history = []
        self.mse_history = []
        self.lp_history = []
        self.p_history = []
        self.lambda_history = []
        self.l0_history = []
        self.history = []

    @staticmethod
    def _l0_promedio(hidden_acts):
        active_counts = (hidden_acts > 0).sum(dim=1).float()
        return active_counts.mean().item()

    def train(self, dataset_path, checkpoint_path):
        dataset = SAEDatasetPairs(dataset_path)
        train_loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)
        n_batches = len(train_loader)
        if n_batches == 0:
            raise ValueError("No hubo batches de entrenamiento. Revisa batch_size.")

        total_steps = self.config.num_epochs * n_batches
        scheduler = PAnnealingScheduler(
            lambda_init=self.config.sparsity_weight,
            total_steps=total_steps,
            warmup_steps=self.config.warmup_steps,
            p_start=self.config.p_start,
            p_end=self.config.p_end,
            calibration_buffer_size=self.config.calibration_buffer_size,
            eps=self.config.lambda_eps,
        )

        optimizer = optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.model.train()
        self.loss_history = []
        self.mse_history = []
        self.lp_history = []
        self.p_history = []
        self.lambda_history = []
        self.l0_history = []
        self.history = []

        global_step = 0
        for epoch in range(self.config.num_epochs):
            epoch_loss = 0.0
            epoch_mse = 0.0
            epoch_lp = 0.0
            epoch_l0 = 0.0
            epoch_p = 0.0
            epoch_lambda = 0.0
            last_p = self.config.p_start
            last_lambda = self.config.sparsity_weight

            for data, _ in train_loader:
                data = data.to(self.config.device)
                p_actual, lambda_actual = scheduler.step(global_step)
                reconstruction, hidden_acts = self.model(data)

                loss_mse = nn.functional.mse_loss(reconstruction, data)
                loss_lp = (torch.abs(hidden_acts) ** p_actual).sum(dim=-1).mean()
                loss = loss_mse + lambda_actual * loss_lp

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # El buffer guarda activaciones recientes para la calibracion de
                # lambda en el siguiente cambio de p, tal como indica Eq. 14.
                scheduler.observe(hidden_acts)

                l0_promedio = self._l0_promedio(hidden_acts)
                epoch_loss += loss.item()
                epoch_mse += loss_mse.item()
                epoch_lp += loss_lp.item()
                epoch_l0 += l0_promedio
                epoch_p += p_actual
                epoch_lambda += lambda_actual
                last_p = p_actual
                last_lambda = lambda_actual
                global_step += 1

            avg_loss = epoch_loss / n_batches
            avg_mse = epoch_mse / n_batches
            avg_lp = epoch_lp / n_batches
            avg_l0 = epoch_l0 / n_batches
            avg_p = epoch_p / n_batches
            avg_lambda = epoch_lambda / n_batches

            epoch_record = {
                "epoch": epoch + 1,
                "loss": avg_loss,
                "mse_loss": avg_mse,
                "lp_loss": avg_lp,
                "l0_promedio": avg_l0,
                "p": last_p,
                "lambda": last_lambda,
                "p_avg": avg_p,
                "lambda_avg": avg_lambda,
            }
            self.history.append(epoch_record)
            self.loss_history.append(avg_loss)
            self.mse_history.append(avg_mse)
            self.lp_history.append(avg_lp)
            self.l0_history.append(avg_l0)
            self.p_history.append(last_p)
            self.lambda_history.append(last_lambda)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(
                    f"Epoch {epoch + 1:03d}/{self.config.num_epochs} | "
                    f"Total Loss: {avg_loss:.6f} | "
                    f"L2(Rec): {avg_mse:.6f} | "
                    f"Lp(Spar): {avg_lp:.4f} | "
                    f"p: {last_p:.4f} | "
                    f"lambda: {last_lambda:.6g} | "
                    f"L0 avg: {avg_l0:.2f}"
                )

        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            build_training_checkpoint(
                model=self.model,
                config=self.config,
                history=self.history,
                model_type="standard_sae",
                trainer_type="PAnnealedSAETrainer",
                extra={
                    "loss_history": self.loss_history,
                    "mse_history": self.mse_history,
                    "lp_history": self.lp_history,
                    "p_history": self.p_history,
                    "lambda_history": self.lambda_history,
                    "l0_history": self.l0_history,
                },
            ),
            checkpoint_path,
        )
        return {
            "checkpoint_path": str(checkpoint_path),
            "loss_history": self.loss_history,
            "mse_history": self.mse_history,
            "lp_history": self.lp_history,
            "p_history": self.p_history,
            "lambda_history": self.lambda_history,
            "l0_history": self.l0_history,
            "history": self.history,
        }

    def save_plot(self, output_path):
        import matplotlib.pyplot as plt

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.plot(self.loss_history, label="Total Loss", linewidth=2)
        plt.plot(self.mse_history, label="L2 Reconstruction", linewidth=2)
        plt.plot(self.lp_history, label="Lp Sparsity", linewidth=2)
        plt.title("P-Annealed SAE Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.show()

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.Matryoshka import MatryoshkaBatchTopKSAE
from models.checkpointing import extract_config, extract_state_dict, load_checkpoint
from .coverage_analysis import CoverageAnalysis


class MatryoshkaCoverageAdapter(nn.Module):

    def __init__(self, model: MatryoshkaBatchTopKSAE):
        super().__init__()
        self.model = model
        self.hidden_dim = model.hidden_dim
        self.input_dim = model.input_dim
        self.k = model.k
        self.nested_sizes = model.nested_sizes

    def forward(self, x):
        output = self.model(x, update_dead=False)
        return output["sae_out"], output["feature_acts"]

    def estimate_theta(self, *args, **kwargs):
        return self.model.estimate_theta(*args, **kwargs)

    def set_inference_theta(self, theta):
        self.model.set_inference_theta(theta)

    def clear_inference_theta(self):
        self.model.clear_inference_theta()


class MatryoshkaCoverageAnalysis(CoverageAnalysis):
    """CoverageAnalysis using MatryoshkaBatchTopKSAE checkpoints."""

    def __init__(
        self,
        model_path,
        dataset_path,
        qnn_weights_path,
        input_dim=100,
        hidden_dim=500,
        nested_sizes=None,
        k=16,
        batch_size=100,
        device="cpu",
        use_theta_inference=True,
        theta=None,
        theta_max_batches=None,
    ):
        self.k = k
        self.nested_sizes = nested_sizes
        self.use_theta_inference = use_theta_inference
        self.theta = theta
        self.theta_max_batches = theta_max_batches
        super().__init__(
            model_path=model_path,
            dataset_path=dataset_path,
            qnn_weights_path=qnn_weights_path,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            batch_size=batch_size,
            device=device,
        )
        if self.use_theta_inference:
            self._setup_theta_inference()

    def _setup_theta_inference(self):
        if self.theta is None:
            theta_loader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                shuffle=False,
                drop_last=True,
            )
            self.theta = self.model.estimate_theta(
                theta_loader,
                device=self.device,
                max_batches=self.theta_max_batches,
            )

        self.model.set_inference_theta(self.theta)
        print(f"Theta Matryoshka BatchTopK inference: {self.theta:.6f}")

    def _load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"No encuentro checkpoint Matryoshka SAE: {self.model_path}")

        checkpoint = load_checkpoint(Path(self.model_path), map_location=self.device)
        checkpoint_config = extract_config(checkpoint)
        state_dict = extract_state_dict(checkpoint)

        self.input_dim = checkpoint_config.get("input_dim", self.input_dim)
        self.hidden_dim = checkpoint_config.get("hidden_dim", self.hidden_dim)
        self.nested_sizes = checkpoint_config.get("nested_sizes", self.nested_sizes)
        self.k = checkpoint_config.get("k", self.k)
        self.batch_size = checkpoint_config.get("batch_size", self.batch_size)

        model = MatryoshkaBatchTopKSAE(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            nested_sizes=self.nested_sizes,
            k=self.k,
            top_k_aux=checkpoint_config.get("top_k_aux", 512),
            n_batches_to_dead=checkpoint_config.get("n_batches_to_dead", 5),
            input_unit_norm=checkpoint_config.get("input_unit_norm", False),
        ).to(self.device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return MatryoshkaCoverageAdapter(model).to(self.device)

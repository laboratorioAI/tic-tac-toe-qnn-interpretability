from pathlib import Path

from torch.utils.data import DataLoader

from models.BatchTopK import BatchTopKSAE
from models.checkpointing import extract_config, extract_state_dict, load_checkpoint
from .coverage_analysis import CoverageAnalysis


class BatchTopKCoverageAnalysis(CoverageAnalysis):
    """CoverageAnalysis usando checkpoints de BatchTopKSAE."""

    def __init__(
        self,
        model_path,
        dataset_path,
        qnn_weights_path,
        input_dim=100,
        hidden_dim=500,
        k=16,
        batch_size=100,
        device="cpu",
        use_theta_inference=True,
        theta=None,
        theta_max_batches=None,
    ):
        self.k = k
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
        print(f"Theta BatchTopK inference: {self.theta:.6f}")

    def _load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"No encuentro checkpoint BatchTopK SAE: {self.model_path}")

        checkpoint = load_checkpoint(Path(self.model_path), map_location=self.device)
        checkpoint_config = extract_config(checkpoint)
        state_dict = extract_state_dict(checkpoint)

        self.input_dim = checkpoint_config.get("input_dim", self.input_dim)
        self.hidden_dim = checkpoint_config.get("hidden_dim", self.hidden_dim)
        self.k = checkpoint_config.get("k", self.k)
        self.batch_size = checkpoint_config.get("batch_size", self.batch_size)

        model = BatchTopKSAE(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            k=self.k,
            l1_coeff=checkpoint_config.get("l1_coeff", 0.0),
            top_k_aux=checkpoint_config.get("top_k_aux", 512),
            aux_penalty=checkpoint_config.get("aux_penalty", 1 / 32),
            n_batches_to_dead=checkpoint_config.get("n_batches_to_dead", 5),
            input_unit_norm=checkpoint_config.get("input_unit_norm", False),
        ).to(self.device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

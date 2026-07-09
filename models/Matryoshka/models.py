from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def default_matryoshka_nested_sizes(hidden_dim: int) -> list[int]:
    """Return five fixed-prefix sizes using the paper's main ratios."""
    ratios = (1 / 32, 3 / 32, 7 / 32, 15 / 32, 1.0)
    sizes = [max(1, round(hidden_dim * ratio)) for ratio in ratios]
    sizes[-1] = hidden_dim

    # Rounding can collide for very small dictionaries; keep a valid prefix list.
    deduped = []
    for size in sizes:
        if not deduped or size > deduped[-1]:
            deduped.append(size)
    if deduped[-1] != hidden_dim:
        deduped.append(hidden_dim)
    return deduped


class MatryoshkaBatchTopKSAE(nn.Module):
    """Matryoshka Sparse Autoencoder.

    Implementa las ecuaciones 3 y 4 de Matryoshka SAE:
    - f(x) = sigma(W_enc x + b_enc)
    - x_hat_m = F.linear(f(x)[:, :m], W_dec[:, :m], b_dec)

    Durante entrenamiento sigma es ReLU + BatchTopK global de lote. Durante
    inferencia, si inference_theta esta definido, BatchTopK se reemplaza por
    JumpReLU determinista con un umbral global.
    """

    def __init__(
        self,
        input_dim: int = 100,
        hidden_dim: int = 250,
        nested_sizes: Iterable[int] | None = None,
        k: int = 16,
        top_k_aux: int = 512,
        n_batches_to_dead: int = 5,
        seed: int | None = None,
        input_unit_norm: bool = False,
    ):
        super().__init__()
        nested_sizes = list(nested_sizes or default_matryoshka_nested_sizes(hidden_dim))
        self._validate_hparams(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            nested_sizes=nested_sizes,
            k=k,
            top_k_aux=top_k_aux,
            n_batches_to_dead=n_batches_to_dead,
        )

        if seed is not None:
            torch.manual_seed(seed)

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.nested_sizes = [int(size) for size in nested_sizes]
        self.k = int(k)
        self.top_k_aux = int(top_k_aux)
        self.n_batches_to_dead = int(n_batches_to_dead)
        self.input_unit_norm = bool(input_unit_norm)

        self.W_enc = nn.Parameter(torch.empty(hidden_dim, input_dim))
        self.b_enc = nn.Parameter(torch.zeros(hidden_dim))
        self.W_dec = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.b_dec = nn.Parameter(torch.zeros(input_dim))
        self.reset_parameters()

        self.register_buffer("num_batches_not_active", torch.zeros(hidden_dim))
        self.inference_theta: float | None = None

    @staticmethod
    def _validate_hparams(
        *,
        input_dim: int,
        hidden_dim: int,
        nested_sizes: list[int],
        k: int,
        top_k_aux: int,
        n_batches_to_dead: int,
    ) -> None:
        if input_dim < 1:
            raise ValueError("input_dim debe ser mayor o igual a 1.")
        if hidden_dim < 1:
            raise ValueError("hidden_dim debe ser mayor o igual a 1.")
        if k < 1:
            raise ValueError("k debe ser mayor o igual a 1.")
        if k > hidden_dim:
            raise ValueError("k no puede ser mayor que hidden_dim.")
        if top_k_aux < 1:
            raise ValueError("top_k_aux debe ser mayor o igual a 1.")
        if n_batches_to_dead < 1:
            raise ValueError("n_batches_to_dead debe ser mayor o igual a 1.")
        if not nested_sizes:
            raise ValueError("nested_sizes no puede estar vacio.")
        if sorted(nested_sizes) != nested_sizes:
            raise ValueError("nested_sizes debe estar ordenado de menor a mayor.")
        if len(set(nested_sizes)) != len(nested_sizes):
            raise ValueError("nested_sizes no debe contener valores repetidos.")
        if nested_sizes[0] < 1:
            raise ValueError("Todos los nested_sizes deben ser mayores o iguales a 1.")
        if nested_sizes[-1] != hidden_dim:
            raise ValueError("El mayor nested_size debe coincidir con hidden_dim.")

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W_enc)
        self.W_dec.data[:] = self.W_enc.t().data
        self.normalize_decoder_weights()

    def preprocess_input(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if not self.input_unit_norm:
            return x, None, None

        x_mean = x.mean(dim=-1, keepdim=True)
        x_centered = x - x_mean
        x_std = x_centered.std(dim=-1, keepdim=True)
        x_normed = x_centered / (x_std + 1e-5)
        return x_normed, x_mean, x_std

    def postprocess_output(
        self,
        x_reconstruct: torch.Tensor,
        x_mean: torch.Tensor | None,
        x_std: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.input_unit_norm:
            if x_mean is None or x_std is None:
                raise ValueError("x_mean y x_std son requeridos cuando input_unit_norm=True.")
            return x_reconstruct * x_std + x_mean
        return x_reconstruct

    @torch.no_grad()
    def normalize_decoder_weights(self) -> None:
        column_norms = self.W_dec.data.norm(dim=0, keepdim=True)
        self.W_dec.data = self.W_dec.data / (column_norms + 1e-8)

    @torch.no_grad()
    def make_decoder_weights_and_grad_unit_norm(self) -> None:
        W_dec_normed = self.W_dec / (self.W_dec.norm(dim=0, keepdim=True) + 1e-8)
        if self.W_dec.grad is not None:
            grad_projection = (self.W_dec.grad * W_dec_normed).sum(dim=0, keepdim=True) * W_dec_normed
            self.W_dec.grad -= grad_projection
        self.W_dec.data = W_dec_normed

    def compute_pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        x_cent = x - self.b_dec
        return F.relu(F.linear(x_cent, self.W_enc, self.b_enc))

    def compute_full_acts(self, x: torch.Tensor) -> torch.Tensor:
        # BatchTopK y JumpReLU actuan sobre activaciones no negativas.
        return self.compute_pre_acts(x)

    def batch_topk(self, acts: torch.Tensor) -> torch.Tensor:
        """Conserva los B*K mayores valores del lote completo."""
        if acts.dim() != 2:
            raise ValueError("BatchTopK espera un tensor 2D [batch_size, hidden_dim].")

        batch_size, hidden_dim = acts.shape
        if hidden_dim != self.hidden_dim:
            raise ValueError(f"hidden_dim esperado={self.hidden_dim}, recibido={hidden_dim}.")

        total_k = min(batch_size * self.k, acts.numel())
        flat = acts.reshape(-1)
        topk = torch.topk(flat, total_k, dim=-1)
        sparse_flat = torch.zeros_like(flat).scatter(-1, topk.indices, topk.values)
        return sparse_flat.reshape_as(acts)

    def jumprelu_threshold(self, acts: torch.Tensor) -> torch.Tensor:
        if self.inference_theta is None:
            raise RuntimeError("Primero define inference_theta con set_inference_theta(theta).")
        theta = torch.as_tensor(self.inference_theta, dtype=acts.dtype, device=acts.device)
        return torch.where(acts >= theta, acts, torch.zeros_like(acts))

    def encode(self, x: torch.Tensor, use_batch_topk: bool = True) -> torch.Tensor:
        x_processed, _, _ = self.preprocess_input(x)
        acts = self.compute_full_acts(x_processed)
        if self.inference_theta is not None:
            return self.jumprelu_threshold(acts)
        if use_batch_topk:
            return self.batch_topk(acts)
        return acts

    def decode_nested(
        self,
        feature_acts: torch.Tensor,
        x_mean: torch.Tensor | None = None,
        x_std: torch.Tensor | None = None,
    ) -> dict[int, torch.Tensor]:
        reconstructions = {}
        for size in self.nested_sizes:
            # Ecuacion 4: usar solo los primeros m latentes y sus columnas W_dec.
            x_hat = F.linear(feature_acts[:, :size], self.W_dec[:, :size], self.b_dec)
            reconstructions[size] = self.postprocess_output(x_hat, x_mean, x_std)
        return reconstructions

    def decode(
        self,
        feature_acts: torch.Tensor,
        x_mean: torch.Tensor | None = None,
        x_std: torch.Tensor | None = None,
        nested_size: int | None = None,
    ) -> torch.Tensor:
        size = self.hidden_dim if nested_size is None else int(nested_size)
        if size not in self.nested_sizes:
            raise ValueError(f"nested_size={size} no existe en nested_sizes={self.nested_sizes}.")
        x_hat = F.linear(feature_acts[:, :size], self.W_dec[:, :size], self.b_dec)
        return self.postprocess_output(x_hat, x_mean, x_std)

    @torch.no_grad()
    def update_inactive_features(self, feature_acts: torch.Tensor) -> None:
        active = feature_acts.sum(dim=0) > 0
        self.num_batches_not_active += (~active).float()
        self.num_batches_not_active[active] = 0

    def get_dead_features_mask(self) -> torch.Tensor:
        return self.num_batches_not_active >= self.n_batches_to_dead

    def get_auxiliary_loss(
        self,
        x_processed: torch.Tensor,
        full_reconstruction_processed: torch.Tensor,
        dense_acts: torch.Tensor,
    ) -> torch.Tensor:
        dead_features = self.get_dead_features_mask()
        num_dead = int(dead_features.sum().item())
        if num_dead == 0:
            return torch.zeros((), dtype=x_processed.dtype, device=x_processed.device)

        residual = x_processed.float() - full_reconstruction_processed.float()
        dead_acts = dense_acts[:, dead_features]
        top_k_aux = min(self.top_k_aux, num_dead)
        topk = torch.topk(dead_acts, top_k_aux, dim=-1)
        aux_acts = torch.zeros_like(dead_acts).scatter(-1, topk.indices, topk.values)
        aux_reconstruction = F.linear(aux_acts, self.W_dec[:, dead_features], None)
        return (aux_reconstruction.float() - residual).pow(2).mean()

    def forward(self, x: torch.Tensor, update_dead: bool | None = None) -> dict[str, object]:
        if update_dead is None:
            update_dead = self.training

        x_processed, x_mean, x_std = self.preprocess_input(x)
        dense_acts = self.compute_full_acts(x_processed)
        feature_acts = (
            self.jumprelu_threshold(dense_acts)
            if self.inference_theta is not None
            else self.batch_topk(dense_acts)
        )

        if update_dead:
            self.update_inactive_features(feature_acts)

        reconstructions_processed = {}
        reconstructions = {}
        for size in self.nested_sizes:
            x_hat_processed = F.linear(feature_acts[:, :size], self.W_dec[:, :size], self.b_dec)
            reconstructions_processed[size] = x_hat_processed
            reconstructions[size] = self.postprocess_output(x_hat_processed, x_mean, x_std)

        full_size = self.nested_sizes[-1]
        aux_loss = self.get_auxiliary_loss(
            x_processed=x_processed,
            full_reconstruction_processed=reconstructions_processed[full_size],
            dense_acts=dense_acts,
        )
        l0_norm = (feature_acts > 0).float().sum(dim=-1).mean()
        num_dead_features = self.get_dead_features_mask().sum()

        return {
            "reconstructions": reconstructions,
            "reconstructions_processed": reconstructions_processed,
            "sae_out": reconstructions[full_size],
            "feature_acts": feature_acts,
            "pre_topk_acts": dense_acts,
            "l0_norm": l0_norm,
            "aux_loss": aux_loss,
            "num_dead_features": num_dead_features,
        }

    @torch.no_grad()
    def estimate_theta(
        self,
        dataloader,
        device: str | torch.device | None = None,
        max_batches: int | None = None,
    ) -> float:
        """Estima theta como el promedio del menor valor positivo que sobrevive BatchTopK."""
        device = torch.device(device) if device is not None else next(self.parameters()).device
        theta_values = []
        was_training = self.training
        self.eval()

        for batch_idx, batch in enumerate(dataloader):
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device)
            x_processed, _, _ = self.preprocess_input(x)
            dense_acts = self.compute_full_acts(x_processed)
            sparse_acts = self.batch_topk(dense_acts)
            positive_survivors = sparse_acts[sparse_acts > 0]
            if positive_survivors.numel() > 0:
                theta_values.append(positive_survivors.min())

            if max_batches is not None and batch_idx + 1 >= max_batches:
                break

        if was_training:
            self.train()

        if not theta_values:
            raise ValueError("No se pudo estimar theta: no hubo activaciones sobrevivientes.")

        return torch.stack(theta_values).mean().item()

    def set_inference_theta(self, theta: float) -> None:
        self.inference_theta = float(theta)

    def clear_inference_theta(self) -> None:
        self.inference_theta = None

    def ablate(self, x: torch.Tensor, k_feature: int, nested_size: int | None = None) -> torch.Tensor:
        x_processed, x_mean, x_std = self.preprocess_input(x)
        dense_acts = self.compute_full_acts(x_processed)
        feature_acts = (
            self.jumprelu_threshold(dense_acts)
            if self.inference_theta is not None
            else self.batch_topk(dense_acts)
        )
        feature_acts = feature_acts.clone()
        feature_acts[:, k_feature] = 0.0
        return self.decode(feature_acts, x_mean, x_std, nested_size=nested_size)

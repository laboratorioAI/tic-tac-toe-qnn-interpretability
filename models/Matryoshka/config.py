from __future__ import annotations

from dataclasses import dataclass, field

from .models import default_matryoshka_nested_sizes


@dataclass
class MatryoshkaSAETrainingConfig:
    """Configuracion para entrenar un Matryoshka SAE con BatchTopK."""

    input_dim: int = 100
    hidden_dim: int = 250
    nested_sizes: list[int] | None = field(default=None)
    batch_size: int = 64
    learning_rate: float = 1e-3
    num_epochs: int = 150
    k: int = 16
    top_k_aux: int = 512
    aux_penalty: float = 1 / 32
    n_batches_to_dead: int = 5
    max_grad_norm: float = 100000.0
    input_unit_norm: bool = False
    seed: int | None = None
    device: str = "cpu"
    drop_last: bool = True

    def __post_init__(self) -> None:
        if self.nested_sizes is None:
            self.nested_sizes = default_matryoshka_nested_sizes(self.hidden_dim)

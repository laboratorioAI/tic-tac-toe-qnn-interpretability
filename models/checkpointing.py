from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


def config_to_dict(config: Any) -> dict[str, Any]:
    """Convierte configs dataclass u objetos simples a dict serializable."""
    if config is None:
        return {}
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, dict):
        return dict(config)
    return dict(vars(config))


def build_training_checkpoint(
    *,
    model: nn.Module,
    config: Any,
    history: Any,
    model_type: str,
    trainer_type: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Formato comun para checkpoints nuevos de todos los SAE."""
    checkpoint: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "config": config_to_dict(config),
        "history": history,
        "model_type": model_type,
        "trainer_type": trainer_type,
    }
    if extra:
        checkpoint.update(extra)
    return checkpoint


def load_checkpoint(path: str | Path, map_location: str | torch.device | None = None) -> Any:
    """Carga un checkpoint desde disco."""
    return torch.load(Path(path), map_location=map_location)


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    """
    Acepta checkpoints nuevos o checkpoints antiguos que eran solo state_dict.

    Esto mantiene compatibilidad con modelos ya entrenados antes de estandarizar
    el formato de guardado.
    """
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def extract_config(checkpoint: Any) -> dict[str, Any]:
    """Devuelve la config embebida si existe; si no, devuelve dict vacio."""
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("config"), dict):
        return checkpoint["config"]
    return {}

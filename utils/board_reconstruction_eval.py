from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, random_split


COLUMNS = [
    "Modelo",
    "Dataset",
    "Board Reconstruction F1",
    "Precision BR",
    "Recall BR",
    "BSP cubiertos",
    "Clasificadores encontrados",
    "precision_min",
]


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "standard_pannealing": {
        "label": "Standard / p-annealing",
        "checkpoint": Path("data/p-annealing/sae_pannealing_10000_partidas_h2000_p1to05_e350.pth"),
        "kind": "standard",
        "batch_size": 512,
        "umbrales": [round(x / 10, 1) for x in range(10)],
        "uses_theta": False,
    },
    "batchtopk": {
        "label": "BatchTopK",
        "checkpoint": Path("data/batchtopK/batchtopk_sae_10000_partidas_h1000_k16.pth"),
        "kind": "batchtopk",
        "batch_size": None,
        "umbrales": [0.0],
        "uses_theta": True,
    },
    "matryoshka": {
        "label": "Matryoshka",
        "checkpoint": Path("data/matryoshka/matryoshka_sae_10000_partidas_h1000_k16.pth"),
        "kind": "matryoshka",
        "batch_size": None,
        "umbrales": [0.0],
        "uses_theta": True,
    },
}


def find_project_root(start: Path) -> Path:
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / "board_reconstruction.py").exists() and (candidate / "dataset.py").exists():
            return candidate
    nested = start.resolve() / "SAULSAE" / "qnn-mechanistic-interpretability"
    if (nested / "board_reconstruction.py").exists() and (nested / "dataset.py").exists():
        return nested
    raise FileNotFoundError("No encontre la raiz de qnn-mechanistic-interpretability.")


def ensure_project_imports(project_root: Path) -> None:
    root_text = str(project_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)


def load_checkpoint_parts(checkpoint_path: Path, device: str):
    from models.checkpointing import extract_config, extract_state_dict, load_checkpoint

    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    return extract_config(checkpoint), extract_state_dict(checkpoint)


def load_model(model_key: str, project_root: Path, device: str):
    ensure_project_imports(project_root)
    spec = MODEL_SPECS[model_key]
    checkpoint_path = project_root / spec["checkpoint"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No encontre el checkpoint: {checkpoint_path}")

    config, state_dict = load_checkpoint_parts(checkpoint_path, device)
    kind = spec["kind"]

    if kind == "standard":
        from models.Standard import SAE

        encoder_weight = state_dict["encoder.0.weight"]
        hidden_dim, input_dim = encoder_weight.shape
        model = SAE(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
    elif kind == "batchtopk":
        from models.BatchTopK import BatchTopKSAE

        input_dim, hidden_dim = state_dict["W_enc"].shape
        model = BatchTopKSAE(
            input_dim=int(config.get("input_dim", input_dim)),
            hidden_dim=int(config.get("hidden_dim", hidden_dim)),
            k=int(config.get("k", 16)),
            l1_coeff=float(config.get("l1_coeff", 0.0)),
            top_k_aux=int(config.get("top_k_aux", 512)),
            aux_penalty=float(config.get("aux_penalty", 1 / 32)),
            n_batches_to_dead=int(config.get("n_batches_to_dead", 100)),
            input_unit_norm=bool(config.get("input_unit_norm", False)),
        ).to(device)
    elif kind == "matryoshka":
        from models.Matryoshka import MatryoshkaBatchTopKSAE

        hidden_dim, input_dim = state_dict["W_enc"].shape
        nested_sizes = config.get("nested_sizes") or [31, 94, 219, 469, hidden_dim]
        model = MatryoshkaBatchTopKSAE(
            input_dim=int(config.get("input_dim", input_dim)),
            hidden_dim=int(config.get("hidden_dim", hidden_dim)),
            nested_sizes=[int(size) for size in nested_sizes],
            k=int(config.get("k", 16)),
            top_k_aux=int(config.get("top_k_aux", 512)),
            n_batches_to_dead=int(config.get("n_batches_to_dead", 100)),
            input_unit_norm=bool(config.get("input_unit_norm", False)),
        ).to(device)
    else:
        raise ValueError(f"Tipo de modelo no soportado: {kind}")

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, config, checkpoint_path


def build_data_splits(
    dataset_path: Path,
    batch_size: int,
    train_ratio: float,
    seed: int,
):
    from dataset import SAEDatasetPairs

    dataset = SAEDatasetPairs(dataset_path)
    train_size = int(train_ratio * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = random_split(
        dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return dataset, train_set, test_set, train_loader, test_loader


def estimate_theta(model, train_set, batch_size: int, device: str) -> float:
    theta_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, drop_last=True)
    theta = float(model.estimate_theta(theta_loader, device=device))
    model.set_inference_theta(theta)
    return theta


def evaluate_model(
    model_key: str,
    *,
    project_root: Path | None = None,
    precision_min: float = 0.80,
    train_ratio: float = 0.8,
    seed: int = 42,
    device: str = "cpu",
):
    project_root = find_project_root(Path.cwd()) if project_root is None else project_root
    ensure_project_imports(project_root)

    from board_reconstruction import BoardReconstruction

    spec = MODEL_SPECS[model_key]
    dataset_path = project_root / "data" / "dataset" / "sae_training_data_final_10000_partidas.pt"
    if not dataset_path.exists():
        raise FileNotFoundError(f"No encontre el dataset: {dataset_path}")

    model, config, checkpoint_path = load_model(model_key, project_root, device)
    batch_size = spec["batch_size"] or int(config.get("batch_size", 512))
    dataset, train_set, test_set, train_loader, test_loader = build_data_splits(
        dataset_path,
        batch_size=batch_size,
        train_ratio=train_ratio,
        seed=seed,
    )

    theta = None
    if spec["uses_theta"]:
        theta = estimate_theta(model, train_set, batch_size=batch_size, device=device)

    br = BoardReconstruction(
        model,
        device=device,
        precision_min=precision_min,
        min_pred_positivos=1,
    )
    br.calibrar(train_loader, umbrales=spec["umbrales"])
    metricas = br.reconstruir(test_loader, devolver_detalle=True)

    row = {
        "Modelo": spec["label"],
        "Dataset": "10000 partidas",
        "Board Reconstruction F1": round(float(metricas["f1"]), 6),
        "Precision BR": round(float(metricas["precision"]), 6),
        "Recall BR": round(float(metricas["recall"]), 6),
        "BSP cubiertos": f"{br.calibracion['bsp_cubiertos']}/{br.NUM_BSP}",
        "Clasificadores encontrados": int(br.calibracion["total_clasificadores"]),
        "precision_min": round(float(precision_min), 2),
    }
    detail = {
        "row": row,
        "model_key": model_key,
        "checkpoint": str(checkpoint_path),
        "dataset_path": str(dataset_path),
        "total_samples": len(dataset),
        "train_samples": len(train_set),
        "test_samples": len(test_set),
        "batch_size": batch_size,
        "train_ratio": train_ratio,
        "seed": seed,
        "device": device,
        "theta": theta,
        "umbrales": spec["umbrales"],
        "metricas": metricas,
        "calibracion": {
            key: value.tolist() if hasattr(value, "tolist") else value
            for key, value in br.calibracion.items()
        },
    }
    return row, detail


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join(["---"] * len(COLUMNS)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[col]) for col in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def write_outputs(
    rows: list[dict[str, Any]],
    details: list[dict[str, Any]],
    output_dir: Path,
    stem: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{stem}.csv"
    md_path = output_dir / f"{stem}.md"
    json_path = output_dir / f"{stem}.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    md_path.write_text(format_markdown_table(rows), encoding="utf-8")
    json_path.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")

    return {"csv": csv_path, "md": md_path, "json": json_path}


def run_and_write_single(
    model_key: str,
    *,
    project_root: Path | None = None,
    output_root: Path | None = None,
    precision_min: float = 0.80,
    device: str = "cpu",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
    project_root = find_project_root(Path.cwd()) if project_root is None else project_root
    output_root = project_root / "results" / "board_reconstruction" if output_root is None else output_root

    row, detail = evaluate_model(
        model_key,
        project_root=project_root,
        precision_min=precision_min,
        device=device,
    )
    model_output_dir = output_root / model_key
    paths = write_outputs(
        [row],
        [detail],
        model_output_dir,
        f"board_reconstruction_{model_key}_10000_precision080",
    )
    return row, detail, paths

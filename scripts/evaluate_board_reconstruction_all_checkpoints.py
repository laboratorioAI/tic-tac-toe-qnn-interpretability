from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, random_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from board_reconstruction import BoardReconstruction
from dataset import SAEDatasetPairs
from models.BatchTopK import BatchTopKSAE
from models.Matryoshka import MatryoshkaBatchTopKSAE
from models.Standard import SAE
from models.checkpointing import extract_config, extract_state_dict, load_checkpoint


PRECISION_MIN = 0.80
TRAIN_RATIO = 0.8
SEED = 42
DEVICE = "cpu"

COLUMNS = [
    "Modelo",
    "Checkpoint",
    "Dataset",
    "Variante",
    "F1 BR",
    "Precision BR",
    "Recall BR",
    "BSP cubiertos",
    "Clasificadores",
    "theta",
    "precision_min",
]

MODEL_DIRS = [
    ("Standard / p-annealing", "standard_pannealing", PROJECT_ROOT / "data" / "p-annealing"),
    ("BatchTopK", "batchtopk", PROJECT_ROOT / "data" / "batchtopK"),
    ("Matryoshka", "matryoshka", PROJECT_ROOT / "data" / "matryoshka"),
]


def dataset_size_from_name(name: str) -> int:
    match = re.search(r"_(\d+)_partidas", name)
    if not match:
        raise ValueError(f"No pude inferir dataset desde el checkpoint: {name}")
    return int(match.group(1))


def variant_from_name(name: str, model_key: str) -> str:
    stem = Path(name).stem
    parts = []

    h_match = re.search(r"_h(\d+)", stem)
    if h_match:
        parts.append(f"h{h_match.group(1)}")

    k_match = re.search(r"_k(\d+)", stem)
    if k_match:
        parts.append(f"k{k_match.group(1)}")

    p_match = re.search(r"_p(\d[^_]*)", stem)
    if p_match:
        parts.append(f"p{p_match.group(1)}")

    e_match = re.search(r"_e(\d+)", stem)
    if e_match:
        parts.append(f"e{e_match.group(1)}")

    aux_match = re.search(r"_(aux[^_]+)", stem)
    if aux_match:
        parts.append(aux_match.group(1))

    dead_match = re.search(r"_(dead\d+)", stem)
    if dead_match:
        parts.append(dead_match.group(1))

    v_match = re.search(r"_v(\d+)$", stem)
    if v_match:
        parts.append(f"v{v_match.group(1)}")

    return " ".join(parts) if parts else model_key


def dataset_path_for_size(size: int) -> Path:
    path = PROJECT_ROOT / "data" / "dataset" / f"sae_training_data_final_{size}_partidas.pt"
    if not path.exists():
        raise FileNotFoundError(f"No encontre dataset para {size}: {path}")
    return path


def build_loaders(dataset_path: Path, batch_size: int):
    dataset = SAEDatasetPairs(dataset_path)
    train_size = int(TRAIN_RATIO * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = random_split(
        dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return dataset, train_set, test_set, train_loader, test_loader


def load_standard(checkpoint_path: Path):
    checkpoint = load_checkpoint(checkpoint_path, map_location=DEVICE)
    state_dict = extract_state_dict(checkpoint)
    encoder_weight = state_dict["encoder.0.weight"]
    hidden_dim, input_dim = encoder_weight.shape
    model = SAE(input_dim=input_dim, hidden_dim=hidden_dim).to(DEVICE)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    config = extract_config(checkpoint)
    config.setdefault("batch_size", 512)
    return model, config


def load_batchtopk(checkpoint_path: Path):
    checkpoint = load_checkpoint(checkpoint_path, map_location=DEVICE)
    config = extract_config(checkpoint)
    state_dict = extract_state_dict(checkpoint)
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
    ).to(DEVICE)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, config


def load_matryoshka(checkpoint_path: Path):
    checkpoint = load_checkpoint(checkpoint_path, map_location=DEVICE)
    config = extract_config(checkpoint)
    state_dict = extract_state_dict(checkpoint)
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
    ).to(DEVICE)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, config


def load_model(model_key: str, checkpoint_path: Path):
    if model_key == "standard_pannealing":
        return load_standard(checkpoint_path)
    if model_key == "batchtopk":
        return load_batchtopk(checkpoint_path)
    if model_key == "matryoshka":
        return load_matryoshka(checkpoint_path)
    raise ValueError(f"Modelo no soportado: {model_key}")


def estimate_theta_if_needed(model_key: str, model, train_set, batch_size: int) -> float | None:
    if model_key not in {"batchtopk", "matryoshka"}:
        return None

    theta_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, drop_last=True)
    theta = float(model.estimate_theta(theta_loader, device=DEVICE))
    model.set_inference_theta(theta)
    return theta


def evaluate_checkpoint(model_label: str, model_key: str, checkpoint_path: Path) -> dict[str, Any]:
    dataset_size = dataset_size_from_name(checkpoint_path.name)
    dataset_path = dataset_path_for_size(dataset_size)

    model, config = load_model(model_key, checkpoint_path)
    batch_size = int(config.get("batch_size", 512))
    dataset, train_set, test_set, train_loader, test_loader = build_loaders(dataset_path, batch_size)

    theta = estimate_theta_if_needed(model_key, model, train_set, batch_size)
    umbrales = [0.0] if model_key in {"batchtopk", "matryoshka"} else [round(x / 10, 1) for x in range(10)]

    br = BoardReconstruction(
        model,
        device=DEVICE,
        precision_min=PRECISION_MIN,
        min_pred_positivos=1,
    )
    br.calibrar(train_loader, umbrales=umbrales)
    metricas = br.reconstruir(test_loader, devolver_detalle=True)

    return {
        "Modelo": model_label,
        "Checkpoint": checkpoint_path.name,
        "Dataset": dataset_size,
        "Variante": variant_from_name(checkpoint_path.name, model_key),
        "F1 BR": round(float(metricas["f1"]), 6),
        "Precision BR": round(float(metricas["precision"]), 6),
        "Recall BR": round(float(metricas["recall"]), 6),
        "BSP cubiertos": f"{br.calibracion['bsp_cubiertos']}/{br.NUM_BSP}",
        "Clasificadores": int(br.calibracion["total_clasificadores"]),
        "theta": None if theta is None else round(theta, 6),
        "precision_min": round(PRECISION_MIN, 2),
        "_detail": {
            "dataset_path": str(dataset_path),
            "total_samples": len(dataset),
            "train_samples": len(train_set),
            "test_samples": len(test_set),
            "batch_size": batch_size,
            "umbrales": umbrales,
            "metricas": metricas,
            "calibracion": {
                key: value.tolist() if hasattr(value, "tolist") else value
                for key, value in br.calibracion.items()
            },
        },
    }


def discover_checkpoints():
    for model_label, model_key, directory in MODEL_DIRS:
        for checkpoint_path in sorted(directory.glob("*.pth")):
            yield model_label, model_key, checkpoint_path


def public_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in COLUMNS}


def markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "| " + " | ".join(["---"] * len(COLUMNS)) + " |",
    ]
    for row in rows:
        values = []
        for col in COLUMNS:
            value = row[col]
            if col == "Checkpoint":
                value = f"`{value}`"
            elif value is None:
                value = "-"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_outputs(rows: list[dict[str, Any]]):
    output_dir = PROJECT_ROOT / "results" / "board_reconstruction"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "board_reconstruction_all_checkpoints_precision080"
    md_path = output_dir / f"{stem}.md"
    csv_path = output_dir / f"{stem}.csv"
    json_path = output_dir / f"{stem}.json"

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["Modelo"], []).append(public_row(row))

    lines = [
        "# Board Reconstruction - Evaluacion extendida de checkpoints",
        "",
        f"precision_min = {PRECISION_MIN:.2f}",
        "",
        "Cada fila evalua el checkpoint contra el dataset correspondiente al numero de partidas indicado en su nombre.",
        "La tabla principal de cierre permanece separada en `board_reconstruction_10000_precision080_summary.md`.",
        "",
    ]
    for model_label, _, _ in MODEL_DIRS:
        lines.append(f"## {model_label}")
        lines.append("")
        lines.append(markdown_table(grouped.get(model_label, [])))
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(public_row(row))

    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return md_path, csv_path, json_path


def main():
    rows = []
    for model_label, model_key, checkpoint_path in discover_checkpoints():
        print(f"\n=== {model_label}: {checkpoint_path.name} ===", flush=True)
        row = evaluate_checkpoint(model_label, model_key, checkpoint_path)
        rows.append(row)
        print(public_row(row), flush=True)

    rows.sort(key=lambda row: (row["Modelo"], int(row["Dataset"]), row["Variante"], row["Checkpoint"]))
    md_path, csv_path, json_path = write_outputs(rows)

    print("\nSalidas generadas:")
    print(f"- md: {md_path}")
    print(f"- csv: {csv_path}")
    print(f"- json: {json_path}")


if __name__ == "__main__":
    main()

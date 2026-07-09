from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location

import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset import SAEDatasetPairs
from models.checkpointing import extract_state_dict, load_checkpoint
from models.Standard import SAE
from TicTacToeConcepts import TicTacToeConcepts

from .qnn_layer1_extractor import QNNLayer1Extractor


def _load_local_coverage_class():
    coverage_path = Path(__file__).resolve().parents[1] / "coverage.py"
    spec = spec_from_file_location("qnn_semantic_coverage", coverage_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"No se pudo cargar Coverage desde {coverage_path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Coverage


Coverage = _load_local_coverage_class()


class CoverageAnalysis:
    """Carga SAE/dataset y ejecuta coverage semantico y pruebas manuales."""

    def __init__(
        self,
        model_path,
        dataset_path,
        qnn_weights_path,
        input_dim=100,
        hidden_dim=500,
        batch_size=100,
        device="cpu",
    ):
        self.model_path = Path(model_path)
        self.dataset_path = Path(dataset_path)
        self.qnn_weights_path = Path(qnn_weights_path)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.device = device
        self.umbrales = torch.tensor([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

        self.model = self._load_model()
        self.dataset = SAEDatasetPairs(self.dataset_path)
        self.activaciones, self.tableros = self._load_tensors()
        self.juez = TicTacToeConcepts(device=device)
        self.qnn = QNNLayer1Extractor(self.qnn_weights_path, device=device)

        self.gt_completo = None
        self.nombres_conceptos = None
        self.coverage_sem = None
        self.resultado_sem = None
        self.resumen_sem = None

    def _load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"No encuentro checkpoint SAE: {self.model_path}")

        model = SAE(self.input_dim, self.hidden_dim).to(self.device)
        state_dict = extract_state_dict(load_checkpoint(self.model_path, map_location=self.device))
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

    def _load_tensors(self):
        loader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=False)
        activaciones = []
        tableros = []
        for activation, board in loader:
            activaciones.append(activation)
            tableros.append(board)
        return torch.cat(activaciones, dim=0), torch.cat(tableros, dim=0)

    def run_semantic_coverage(self):
        self.gt_completo, self.nombres_conceptos = self.juez.generar_ground_truth(self.tableros)

        loader_activaciones = DataLoader(self.activaciones, batch_size=self.batch_size, shuffle=False)
        eval_loader = DataLoader(
            TensorDataset(self.activaciones, self.gt_completo),
            batch_size=self.batch_size,
            shuffle=False,
        )

        self.coverage_sem = Coverage(
            model=self.model,
            dataloader=loader_activaciones,
            device=self.device,
            concept_names=self.nombres_conceptos,
            nombre="coverage_semantico",
        )
        self.coverage_sem.obtener_maximo_historico()
        self.resultado_sem = self.coverage_sem.calcular_metricas_dataset(
            umbrales=self.umbrales,
            dataloader=eval_loader,
            devolver_confusion=True,
            ignorar_conceptos_ausentes=False,
        )
        self.resumen_sem = self.coverage_sem.resumen_detectores(self.resultado_sem, self.umbrales)
        return self.resultado_sem, self.resumen_sem

    def print_detector_table(self, resumen, title="Detectores"):
        print(title)
        print("#" * 120)
        print(
            f"{'idx':>3} | {'concepto':<35} | {'feat':>4} | {'thr':>4} | "
            f"{'F1':>7} | {'Prec':>7} | {'Rec':>7} | {'Pos':>5} | {'TP':>5} | {'FP':>5} | {'FN':>5}"
        )
        print("-" * 120)
        for row in resumen:
            print(
                f"{row['concept_idx']:>3} | {row['concept_name']:<35} | {row['feature_idx']:>4} | "
                f"{row['threshold']:.1f} | {row['f1']:>7.4f} | {row['precision']:>7.4f} | "
                f"{row['recall']:>7.4f} | {row['positivos_reales']:>5} | "
                f"{row.get('TP', 0):>5.0f} | {row.get('FP', 0):>5.0f} | {row.get('FN', 0):>5.0f}"
            )

    def print_topk_detector_table(self, resumen_topk, title="Top-k detectores"):
        print(title)
        print("#" * 135)
        print(
            f"{'idx':>3} | {'concepto':<35} | {'rank':>4} | {'feat':>4} | {'thr':>4} | "
            f"{'F1':>7} | {'gap':>7} | {'Prec':>7} | {'Rec':>7} | "
            f"{'Pos':>5} | {'TP':>5} | {'FP':>5} | {'FN':>5}"
        )
        print("-" * 135)

        for row in resumen_topk:
            print(
                f"{row['concept_idx']:>3} | {row['concept_name']:<35} | "
                f"{row['rank']:>4} | {row['feature_idx']:>4} | "
                f"{row['threshold']:.1f} | {row['f1']:>7.4f} | "
                f"{row['gap_to_best']:>7.4f} | {row['precision']:>7.4f} | "
                f"{row['recall']:>7.4f} | {row['positivos_reales']:>5} | "
                f"{row.get('TP', 0):>5.0f} | {row.get('FP', 0):>5.0f} | "
                f"{row.get('FN', 0):>5.0f}"
            )

    def concept_index(self, name):
        if self.nombres_conceptos is None:
            self.run_semantic_coverage()

        norm = lambda value: " ".join(value.strip().lower().split())
        target = norm(name)
        normalized = [norm(item) for item in self.nombres_conceptos]

        aliases = {
            "amenaza x": "tres o en linea (amenaza para x)",
            "amenaza para x": "tres o en linea (amenaza para x)",
            "amenaza o": "tres x en linea (amenaza para o)",
            "amenaza para o": "tres x en linea (amenaza para o)",
        }

        if target in normalized:
            return normalized.index(target)
        if target in aliases and aliases[target] in normalized:
            return normalized.index(aliases[target])
        raise ValueError(f"No se encontro concepto: {name}")

    @staticmethod
    def confusion_metrics(y_true, y_pred):
        y_true = y_true.to(torch.int64)
        y_pred = y_pred.to(torch.int64)
        tp = int(((y_true == 1) & (y_pred == 1)).sum().item())
        tn = int(((y_true == 0) & (y_pred == 0)).sum().item())
        fp = int(((y_true == 0) & (y_pred == 1)).sum().item())
        fn = int(((y_true == 1) & (y_pred == 0)).sum().item())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        acc = (tp + tn) / max(1, tp + tn + fp + fn)
        return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "Precision": precision, "Recall": recall, "F1": f1, "Accuracy": acc}

    def evaluate_manual(self, concept_name, boards_pos, boards_neg, show_detail=True):
        if self.resumen_sem is None:
            self.run_semantic_coverage()

        concept_idx = self.concept_index(concept_name)
        detector = self.resumen_sem[concept_idx]
        feature_idx = detector["feature_idx"]
        threshold_idx = detector["threshold_idx"]
        threshold = detector["threshold"]
        threshold_single = self.umbrales[threshold_idx : threshold_idx + 1]

        boards_eval = torch.cat(
            [
                torch.as_tensor(boards_pos, dtype=torch.int64),
                torch.as_tensor(boards_neg, dtype=torch.int64),
            ],
            dim=0,
        )
        y_expected = torch.tensor([1] * len(boards_pos) + [0] * len(boards_neg), dtype=torch.int64)
        gt_eval, _ = self.juez.generar_ground_truth(boards_eval)
        y_true = gt_eval[:, concept_idx].to(torch.int64)

        predictions = []
        activations = []
        for board in boards_eval:
            qnn_activation = self.qnn.activation_from_board(board.numpy(), player_index=1)
            phi, sae_activation = self.coverage_sem.binarizacion(qnn_activation.unsqueeze(0), threshold_single)
            predictions.append(int(phi[0, feature_idx, 0].item()))
            activations.append(float(sae_activation[0, feature_idx].item()))

        y_pred = torch.tensor(predictions, dtype=torch.int64)
        activations = torch.tensor(activations, dtype=torch.float32)
        metrics = self.confusion_metrics(y_true, y_pred)
        label_matches = int((y_expected == y_true).sum().item())

        print("=" * 120)
        print(f"Concepto: {self.nombres_conceptos[concept_idx]}")
        print(
            f"Detector: feature={feature_idx} | threshold={threshold:.1f} | "
            f"dataset F1={detector['f1']:.4f} | precision={detector['precision']:.4f} | recall={detector['recall']:.4f}"
        )
        print(f"Etiquetas esperadas vs juez: {label_matches}/{len(y_expected)}")
        print(f"y_true juez: {y_true.tolist()}")
        print(f"y_pred SAE : {y_pred.tolist()}")
        print(
            f"Manual -> TP={metrics['TP']} TN={metrics['TN']} FP={metrics['FP']} FN={metrics['FN']} | "
            f"P={metrics['Precision']:.4f} R={metrics['Recall']:.4f} F1={metrics['F1']:.4f} Acc={metrics['Accuracy']:.4f}"
        )
        print("=" * 120)

        if show_detail:
            for i, board_activation in enumerate(activations):
                state = "TP" if y_true[i] == 1 and y_pred[i] == 1 else (
                    "TN" if y_true[i] == 0 and y_pred[i] == 0 else (
                        "FP" if y_true[i] == 0 and y_pred[i] == 1 else "FN"
                    )
                )
                print(
                    f"Tab {i + 1:02d} | esperado={int(y_expected[i])} | juez={int(y_true[i])} | "
                    f"act={float(board_activation):.6f} | pred={int(y_pred[i])} | {state}"
                )

        return {
            "detector": detector,
            "boards_eval": boards_eval,
            "y_expected": y_expected,
            "y_true": y_true,
            "y_pred": y_pred,
            "activations": activations,
            "metrics": metrics,
        }

    def sample_dataset_boards(self, concept_name, amount=10, seed=42):
        if self.gt_completo is None:
            self.run_semantic_coverage()

        concept_idx = self.concept_index(concept_name)
        gt_concept = self.gt_completo[:, concept_idx].to(torch.int64)
        idx_pos = (gt_concept == 1).nonzero(as_tuple=True)[0]
        idx_neg = (gt_concept == 0).nonzero(as_tuple=True)[0]

        if len(idx_pos) < amount or len(idx_neg) < amount:
            raise ValueError(f"No hay suficientes ejemplos: pos={len(idx_pos)}, neg={len(idx_neg)}")

        generator = torch.Generator().manual_seed(seed)
        selected_pos = idx_pos[torch.randperm(len(idx_pos), generator=generator)[:amount]]
        selected_neg = idx_neg[torch.randperm(len(idx_neg), generator=generator)[:amount]]
        return self.tableros[selected_pos].to(torch.int64), self.tableros[selected_neg].to(torch.int64)

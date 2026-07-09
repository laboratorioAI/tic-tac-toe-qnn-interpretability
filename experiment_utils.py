"""
Compatibilidad para notebooks antiguos.

Las clases ahora viven en modulos separados dentro de utils/.
Puedes importar directamente desde utils, por ejemplo:

    from utils import CoverageAnalysis

Este archivo queda como fachada para no romper imports existentes.
"""

from utils import (
    SAE,
    CoverageAnalysis,
    ExperimentPaths,
    MatBoardLoader,
    MatryoshkaBatchTopKSAE,
    MatryoshkaSAETrainer,
    MatryoshkaSAETrainingConfig,
    PAnnealedSAETrainer,
    PAnnealedSAETrainingConfig,
    PAnnealingScheduler,
    QNNLayer1Extractor,
    SAEDatasetBuilder,
    SAETrainer,
    SAETrainingConfig,
    BatchTopKSAE,
    BatchTopKSAETrainer,
    BatchTopKSAETrainingConfig,
    BatchTopKCoverageAnalysis,
    MatryoshkaCoverageAnalysis,
)

__all__ = [
    "SAE",
    "CoverageAnalysis",
    "ExperimentPaths",
    "MatBoardLoader",
    "MatryoshkaBatchTopKSAE",
    "MatryoshkaSAETrainer",
    "MatryoshkaSAETrainingConfig",
    "PAnnealingScheduler",
    "PAnnealedSAETrainer",
    "PAnnealedSAETrainingConfig",
    "QNNLayer1Extractor",
    "SAEDatasetBuilder",
    "SAETrainer",
    "SAETrainingConfig",
    "BatchTopKSAE",
    "BatchTopKSAETrainer",
    "BatchTopKSAETrainingConfig",
    "BatchTopKCoverageAnalysis",
    "MatryoshkaCoverageAnalysis",
]

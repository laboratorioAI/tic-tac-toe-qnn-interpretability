from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExperimentPaths:
    root: Path = Path(".")
    data_dir: Path = Path("data")
    qnn_weights: Path = Path("data/QNN_Trained_Model.mat")
    mat_boards: Path = Path("data/data_matlab/partidas_para_python_10000_partidas.mat")
    dataset_pt: Path = Path("data/dataset/sae_training_data_final_10000_partidas.pt")
    sae_checkpoint: Path = Path("data/p-annealing/sae_pannealing_1000_partidas_h2000_v3")
    training_plot: Path = Path("data/sae_training_plot.png")

    def resolve(self):
        self.root = Path(self.root)
        self.data_dir = self.root / self.data_dir
        self.qnn_weights = self.root / self.qnn_weights
        self.mat_boards = self.root / self.mat_boards
        self.dataset_pt = self.root / self.dataset_pt
        self.sae_checkpoint = self.root / self.sae_checkpoint
        self.training_plot = self.root / self.training_plot
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self

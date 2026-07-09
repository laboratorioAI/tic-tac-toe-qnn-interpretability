from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat


class MatBoardLoader:
    """Extrae tableros 5x5 desde archivos .mat generados por MATLAB."""

    PREFERRED_KEYS = (
        "boards_all_shuffled",
        "history_games",
        "boards",
    )

    def __init__(self, mat_path):
        self.mat_path = Path(mat_path)

    def load_boards(self):
        if not self.mat_path.exists():
            raise FileNotFoundError(f"No encuentro archivo .mat: {self.mat_path}")

        data = loadmat(self.mat_path)
        boards = []

        for key in self.PREFERRED_KEYS:
            if key in data:
                self._collect_boards(data[key], boards)
                if boards:
                    break

        if not boards:
            available = ", ".join(k for k in data.keys() if not k.startswith("__"))
            raise ValueError(f"No se encontraron tableros 5x5 en {self.mat_path}. Variables: {available}")

        return [torch.tensor(board, dtype=torch.int64) for board in boards]

    def _collect_boards(self, value, boards):
        arr = np.asarray(value)

        if arr.dtype == object:
            for item in arr.flat:
                self._collect_boards(item, boards)
            return

        squeezed = np.squeeze(arr)

        if squeezed.shape == (5, 5):
            boards.append(squeezed.astype(np.int64))
            return

        if squeezed.ndim == 3:
            if squeezed.shape[:2] == (5, 5):
                for idx in range(squeezed.shape[2]):
                    boards.append(squeezed[:, :, idx].astype(np.int64))
                return
            if squeezed.shape[1:] == (5, 5):
                for idx in range(squeezed.shape[0]):
                    boards.append(squeezed[idx].astype(np.int64))
                return

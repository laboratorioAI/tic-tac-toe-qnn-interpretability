from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.io import loadmat


class QNNLayer1Extractor:
    """Reconstruye la primera capa QNN y produce activaciones de dimension 100."""

    def __init__(self, weights_path, device="cpu"):
        self.weights_path = Path(weights_path)
        self.device = device
        self.layer = self._load_layer().to(device)
        self.layer.eval()

    def _load_layer(self):
        if not self.weights_path.exists():
            raise FileNotFoundError(f"No encuentro pesos QNN: {self.weights_path}")

        weights_data = loadmat(self.weights_path)
        weights_raw = weights_data["weights"]
        layer1_params = weights_raw[0][0]
        weights = layer1_params[:, :-1]
        bias = layer1_params[:, -1]

        layer = nn.Linear(75, 100)
        with torch.no_grad():
            layer.weight.data = torch.tensor(weights, dtype=torch.float32)
            layer.bias.data = torch.tensor(bias, dtype=torch.float32)
        return layer

    @staticmethod
    def board_to_feature(board, player_index=1):
        if player_index not in (1, 2):
            raise ValueError("player_index debe ser 1 o 2.")

        board = np.asarray(board, dtype=np.float32)
        if board.shape != (5, 5):
            board = board.reshape(5, 5)

        feature = torch.zeros(75, dtype=torch.float32)
        feature[:25] = torch.tensor(board == player_index, dtype=torch.float32).reshape(-1)
        feature[25:50] = torch.tensor(board == 3 - player_index, dtype=torch.float32).reshape(-1)
        feature[50:] = torch.tensor(board == 0, dtype=torch.float32).reshape(-1)
        return feature

    def activation_from_board(self, board, player_index=1):
        feature = self.board_to_feature(board, player_index=player_index).to(self.device)
        with torch.no_grad():
            return torch.relu(self.layer(feature)).cpu()

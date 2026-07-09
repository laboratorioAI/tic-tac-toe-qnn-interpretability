from pathlib import Path

import torch

from .mat_board_loader import MatBoardLoader


class SAEDatasetBuilder:
    """Construye pares (activacion_qnn, tablero) y los guarda en .pt."""

    def __init__(self, qnn_extractor, player_index=1):
        self.qnn_extractor = qnn_extractor
        self.player_index = player_index

    def build_from_mat(self, mat_path, output_path):
        boards = MatBoardLoader(mat_path).load_boards()
        pairs = []

        for board in boards:
            activation = self.qnn_extractor.activation_from_board(
                board.numpy(),
                player_index=self.player_index,
            )
            pairs.append((activation.float(), board.float()))

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pairs, output_path)
        return {
            "output_path": str(output_path),
            "num_boards": len(pairs),
        }

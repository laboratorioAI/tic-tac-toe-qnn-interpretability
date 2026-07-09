import torch
from torch.utils.data import Dataset

class SAEDatasetPairs(Dataset):
    """
    Cargador de datos simple.
    Lee el archivo .pt que contiene las parejas (Activación, Tablero).
    """
    def __init__(self, pt_file_path):
        try:
            # Carga el archivo completo en la RAM (es rápido para este tamaño)
            self.data = torch.load(pt_file_path)
        except FileNotFoundError:
            raise FileNotFoundError(f" No encuentro el archivo de datos: {pt_file_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        activation, board = self.data[idx]
        # Devolvemos tensores float para que PyTorch no se queje
        return activation.float(), board.float()
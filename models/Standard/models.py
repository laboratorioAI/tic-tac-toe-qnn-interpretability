import torch.nn as nn

class SAE(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, input_dim),
            nn.ReLU()
        )

    def forward(self,x):
        hidden_features = self.encoder(x)
        reconstructed_x = self.decoder(hidden_features)
        return reconstructed_x, hidden_features
    
    def ablate(self, x, k_feature):
        hidden = self.encoder(x)
        hidden_ablated = hidden.clone()
        # Apagamos la columna k_feature
        hidden_ablated[:, k_feature] = 0
        return self.decoder(hidden_ablated)



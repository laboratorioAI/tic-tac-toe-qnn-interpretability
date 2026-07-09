import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchTopKSAE(nn.Module):
    """BatchTopK SAE para activaciones QNN de tableros.

    El nucleo arquitectonico sigue el repo del paper: centrar con b_dec, ReLU, BatchTopK,
    reconstruccion lineal y losses opcionales L1/auxiliary.
    """

    def __init__(
        self,
        input_dim=100,
        hidden_dim=500,
        k=16,
        l1_coeff=0.0,
        top_k_aux=512,
        aux_penalty=1 / 32,
        n_batches_to_dead=5,
        seed=42,
        input_unit_norm=False,
    ):
        super().__init__()
        if k < 1:
            raise ValueError("k debe ser mayor o igual a 1.")
        if k > hidden_dim:
            raise ValueError("k no puede ser mayor que hidden_dim.")
        if top_k_aux < 1:
            raise ValueError("top_k_aux debe ser mayor o igual a 1.")
        if n_batches_to_dead < 1:
            raise ValueError("n_batches_to_dead debe ser mayor o igual a 1.")

        if seed is not None:
            torch.manual_seed(seed)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.k = k
        self.l1_coeff = l1_coeff
        self.top_k_aux = top_k_aux
        self.aux_penalty = aux_penalty
        self.n_batches_to_dead = n_batches_to_dead
        self.input_unit_norm = input_unit_norm

        self.W_enc = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.b_enc = nn.Parameter(torch.zeros(hidden_dim))
        self.W_dec = nn.Parameter(torch.empty(hidden_dim, input_dim))
        self.b_dec = nn.Parameter(torch.zeros(input_dim))
        self.reset_parameters()

        self.register_buffer("num_batches_not_active", torch.zeros(hidden_dim))
        self.inference_theta = None

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.W_enc)
        nn.init.zeros_(self.b_enc)
        nn.init.zeros_(self.b_dec)
        self.W_dec.data[:] = self.W_enc.t().data
        self.normalize_decoder_weights()

    def preprocess_input(self, x):
        if not self.input_unit_norm:
            return x, None, None

        x_mean = x.mean(dim=-1, keepdim=True)
        x_centered = x - x_mean
        x_std = x_centered.std(dim=-1, keepdim=True)
        x_normed = x_centered / (x_std + 1e-5)
        return x_normed, x_mean, x_std

    def postprocess_output(self, x_reconstruct, x_mean, x_std):
        if self.input_unit_norm:
            return x_reconstruct * x_std + x_mean
        return x_reconstruct

    @torch.no_grad()
    def normalize_decoder_weights(self):
        self.W_dec.data = self.W_dec.data / (self.W_dec.data.norm(dim=-1, keepdim=True) + 1e-8)

    @torch.no_grad()
    def make_decoder_weights_and_grad_unit_norm(self):
        W_dec_normed = self.W_dec / (self.W_dec.norm(dim=-1, keepdim=True) + 1e-8)
        if self.W_dec.grad is not None:
            grad_projection = (self.W_dec.grad * W_dec_normed).sum(-1, keepdim=True) * W_dec_normed
            self.W_dec.grad -= grad_projection
        self.W_dec.data = W_dec_normed

    @torch.no_grad()
    def update_inactive_features(self, acts_topk):
        active = acts_topk.sum(dim=0) > 0
        self.num_batches_not_active += (~active).float()
        self.num_batches_not_active[active] = 0

    def compute_pre_topk_acts(self, x):
        x_cent = x - self.b_dec
        return F.relu(x_cent @ self.W_enc + self.b_enc)

    def batch_topk(self, acts):
        """Conserva los batch_size * k valores mas altos de todo el batch."""
        if acts.dim() != 2:
            raise ValueError("BatchTopK espera un tensor 2D: [batch_size, hidden_dim].")

        batch_size, hidden_dim = acts.shape
        if hidden_dim != self.hidden_dim:
            raise ValueError(f"hidden_dim esperado={self.hidden_dim}, recibido={hidden_dim}.")

        total_k = min(batch_size * self.k, acts.numel())
        flat = acts.reshape(-1)
        topk = torch.topk(flat, total_k, dim=-1)
        sparse_flat = torch.zeros_like(flat).scatter(-1, topk.indices, topk.values)
        return sparse_flat.reshape_as(acts)

    @torch.no_grad()
    def estimate_theta(self, dataloader, device=None, max_batches=None):
        """Estima el umbral theta como el promedio del menor valor que sobrevive BatchTopK."""
        device = device or next(self.parameters()).device
        theta_values = []
        was_training = self.training
        self.eval()

        for batch_idx, batch in enumerate(dataloader):
            if isinstance(batch, (tuple, list)):
                x = batch[0]
            else:
                x = batch

            x = x.to(device)
            x_processed, _, _ = self.preprocess_input(x)
            acts = self.compute_pre_topk_acts(x_processed)
            acts_topk = self.batch_topk(acts)
            sobrevivientes = acts_topk[acts_topk > 0]
            if sobrevivientes.numel() > 0:
                theta_values.append(sobrevivientes.min())

            if max_batches is not None and batch_idx + 1 >= max_batches:
                break

        if was_training:
            self.train()

        if not theta_values:
            raise ValueError("No se pudo estimar theta: no hubo activaciones sobrevivientes.")

        return torch.stack(theta_values).mean().item()

    def set_inference_theta(self, theta):
        """Activa inferencia independiente del batch usando un theta escalar fijo."""
        self.inference_theta = float(theta)

    def clear_inference_theta(self):
        """Vuelve a usar BatchTopK dependiente del batch en forward()."""
        self.inference_theta = None

    def theta_topk(self, acts):
        """Conserva activaciones mayores a theta para inferencia estable por muestra."""
        if self.inference_theta is None:
            raise RuntimeError("Primero define inference_theta con set_inference_theta(theta).")

        theta = torch.as_tensor(self.inference_theta, dtype=acts.dtype, device=acts.device)
        return torch.where(acts > theta, acts, torch.zeros_like(acts))

    def encode(self, x, use_batch_topk=True):
        x, _, _ = self.preprocess_input(x)
        acts = self.compute_pre_topk_acts(x)
        if self.inference_theta is not None:
            return self.theta_topk(acts)
        if use_batch_topk:
            return self.batch_topk(acts)
        return acts

    def decode(self, hidden_acts, x_mean=None, x_std=None):
        x_reconstruct = hidden_acts @ self.W_dec + self.b_dec
        return self.postprocess_output(x_reconstruct, x_mean, x_std)

    def get_auxiliary_loss(self, x, x_reconstruct, acts):
        if self.aux_penalty == 0:
            return torch.tensor(0.0, dtype=x.dtype, device=x.device)

        dead_features = self.num_batches_not_active >= self.n_batches_to_dead
        num_dead = int(dead_features.sum().item())
        if num_dead == 0:
            return torch.tensor(0.0, dtype=x.dtype, device=x.device)

        residual = x.float() - x_reconstruct.float()
        dead_acts = acts[:, dead_features]
        top_k_aux = min(self.top_k_aux, num_dead)
        acts_topk_aux = torch.topk(dead_acts, top_k_aux, dim=-1)
        acts_aux = torch.zeros_like(dead_acts).scatter(-1, acts_topk_aux.indices, acts_topk_aux.values)
        x_reconstruct_aux = acts_aux @ self.W_dec[dead_features]
        return self.aux_penalty * (x_reconstruct_aux.float() - residual).pow(2).mean()

    def loss_dict(self, x, update_dead=None):
        if update_dead is None:
            update_dead = self.training

        x_processed, x_mean, x_std = self.preprocess_input(x)
        acts = self.compute_pre_topk_acts(x_processed)
        acts_topk = self.batch_topk(acts)
        x_reconstruct_processed = acts_topk @ self.W_dec + self.b_dec

        if update_dead:
            self.update_inactive_features(acts_topk)

        l2_loss = (x_reconstruct_processed.float() - x_processed.float()).pow(2).mean()
        l1_norm = acts_topk.float().abs().sum(dim=-1).mean()
        l1_loss = self.l1_coeff * l1_norm
        l0_norm = (acts_topk > 0).float().sum(dim=-1).mean()
        aux_loss = self.get_auxiliary_loss(x_processed, x_reconstruct_processed, acts)
        loss = l2_loss + l1_loss + aux_loss
        num_dead_features = (self.num_batches_not_active > self.n_batches_to_dead).sum()
        sae_out = self.postprocess_output(x_reconstruct_processed, x_mean, x_std)

        return {
            "sae_out": sae_out,
            "feature_acts": acts_topk,
            "pre_topk_acts": acts,
            "num_dead_features": num_dead_features,
            "loss": loss,
            "l1_loss": l1_loss,
            "l2_loss": l2_loss,
            "l0_norm": l0_norm,
            "l1_norm": l1_norm,
            "aux_loss": aux_loss,
        }

    def forward(self, x):
        if self.inference_theta is not None:
            x_processed, x_mean, x_std = self.preprocess_input(x)
            acts = self.compute_pre_topk_acts(x_processed)
            acts_theta = self.theta_topk(acts)
            x_reconstruct_processed = acts_theta @ self.W_dec + self.b_dec
            sae_out = self.postprocess_output(x_reconstruct_processed, x_mean, x_std)
            return sae_out, acts_theta

        output = self.loss_dict(x, update_dead=False)
        return output["sae_out"], output["feature_acts"]

    def ablate(self, x, k_feature):
        x_processed, x_mean, x_std = self.preprocess_input(x)
        acts = self.compute_pre_topk_acts(x_processed)
        hidden_acts = self.theta_topk(acts) if self.inference_theta is not None else self.batch_topk(acts)
        hidden_ablated = hidden_acts.clone()
        hidden_ablated[:, k_feature] = 0
        return self.decode(hidden_ablated, x_mean, x_std)

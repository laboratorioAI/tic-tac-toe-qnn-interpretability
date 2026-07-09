import torch
from collections import defaultdict


class BoardReconstruction:
    """
    Implementa la métrica Board Reconstruction del paper:

        "Measuring Progress in Dictionary Learning for Language Model
        Interpretability with Board Game Models"
        Karvonen et al., NeurIPS 2024.

    Algoritmo (Ec. 4 y 5 del paper):
    ---------------------------------
    1. CALIBRACIÓN (conjunto train):
       - Calcular el máximo histórico f_max por neurona SAE.
       - Para cada umbral t en [0, 0.1, ..., 0.9]:
           Binarizar: phi(x) = 1 si f_i(x) > t * f_max_i
       - Calcular la precisión de phi como clasificador para cada BSP.
       - Identificar clasificadores de alta precisión (>= 0.95).

    2. RECONSTRUCCIÓN (conjunto test):
       - Para cada BSP j: predecir 1 si algún clasificador de alta precisión
         está activo (regla OR).
       - Calcular F1 promedio sobre todos los estados del tablero.

    BSPs utilizados (Board State Properties):
    -----------------------------------------
    50 BSPs posicionales: para cada una de las 25 casillas, si el jugador X
    (valor 1) la ocupa, y si el jugador O (valor 2) la ocupa.
    Equivalente a G_board_state del paper, adaptado al tablero 5x5.
    """

    NUM_BSP = 50  # 25 posiciones × 2 jugadores

    def __init__(self, model, device="cpu", precision_min=0.95, min_pred_positivos=1):
        """
        Parámetros
        ----------
        model : SAE
            Modelo SAE con arquitectura encoder/decoder (ver models.py).
            Su forward devuelve (reconstruccion, activaciones_ocultas).
        device : str
            Dispositivo de cómputo: 'cpu' o 'cuda'.
        """
        self.model = model.to(device)
        self.device = device
        self.precision_min = precision_min
        self.min_pred_positivos = min_pred_positivos
        self.num_features = self._infer_num_features(model)

        # Estado interno (se rellena en calibrar())
        self.f_max = None
        self.clasificadores = None  # dict: BSP_j -> [(t, k_feature), ...]
        self.calibracion = None

    # ------------------------------------------------------------------
    # Helpers privados
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_num_features(model):
        if hasattr(model, "hidden_dim"):
            return int(model.hidden_dim)

        encoder = getattr(model, "encoder", None)
        if encoder is not None and hasattr(encoder, "out_features"):
            return int(encoder.out_features)

        try:
            first_layer = encoder[0]
            if hasattr(first_layer, "out_features"):
                return int(first_layer.out_features)
        except (TypeError, IndexError):
            pass

        raise ValueError("No se pudo inferir el numero de features del SAE.")

    def _activaciones(self, x):
        """Devuelve las activaciones ocultas f(x) del SAE. Shape: [B, hidden]."""
        x = x.to(self.device)
        with torch.no_grad():
            salida = self.model(x)

        if isinstance(salida, dict):
            for key in ("hidden_acts", "feature_acts", "features", "hidden"):
                if key in salida:
                    return salida[key]
            raise ValueError("El modelo devolvio un dict sin activaciones ocultas reconocibles.")

        if isinstance(salida, (tuple, list)) and len(salida) >= 2:
            return salida[1]

        raise ValueError("El modelo debe devolver (reconstruccion, hidden_acts).")

    @staticmethod
    def _bsps_desde_tablero(tableros):
        """
        Convierte un batch de tableros en una matriz de BSPs posicionales.

        Parámetros
        ----------
        tableros : torch.Tensor  shape [B, 25]  (tablero aplanado)
            Valores esperados: 0 = vacío, 1 = jugador X, 2 = jugador O.

        Retorna
        -------
        torch.Tensor  shape [B, 50]  (dtype float)
            Columnas 0–24: casilla_j ocupada por X.
            Columnas 25–49: casilla_j ocupada por O.
        """
        if tableros.ndim == 3:  # [B, 5, 5]
            tableros = tableros.reshape(tableros.size(0), -1)
        elif tableros.ndim == 1:
            tableros = tableros.reshape(1, -1)

        if tableros.ndim != 2 or tableros.shape[1] != 25:
            raise ValueError(
                "tableros debe tener shape [B,25], [B,5,5] o [25]; "
                f"llego {tuple(tableros.shape)}."
            )

        jugador_x = (tableros == 1).float()  # [B, 25]
        jugador_o = (tableros == 2).float()  # [B, 25]
        return torch.cat([jugador_x, jugador_o], dim=1)  # [B, 50]

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def calibrar(self, dataloader, umbrales=None, precision_min=None, min_pred_positivos=None):
        """
        [PASO 1] Calibración sobre el conjunto de entrenamiento.

        Recorre el dataloader, calcula f_max y encuentra los clasificadores
        de alta precisión (precisión >= 0.95) para cada BSP.

        Parámetros
        ----------
        dataloader : DataLoader
            Debe devolver batches de (activacion_qnn, tablero_aplanado).
        umbrales : list[float] | None
            Umbrales t a evaluar. Por defecto: [0.0, 0.1, ..., 0.9].
        """
        if umbrales is None:
            umbrales = [round(t, 1) for t in torch.linspace(0, 1, 10, device="cpu").tolist()[:-1]]
            # → [0.0, 0.1, 0.2, ..., 0.9]  (sin incluir 1.0)

        precision_min = self.precision_min if precision_min is None else precision_min
        min_pred_positivos = self.min_pred_positivos if min_pred_positivos is None else min_pred_positivos
        self.model.eval()

        # ---- 1a. Calcular f_max histórico ----
        print("Calculando f_max histórico...")
        f_max = torch.zeros(self.num_features, device=self.device)
        todas_act = []
        todos_bsp = []
        total_muestras = 0

        with torch.no_grad():
            for activacion, tablero in dataloader:
                act = self._activaciones(activacion)
                bsp = self._bsps_desde_tablero(tablero).to(self.device)
                if act.ndim != 2 or act.shape[1] != self.num_features:
                    raise ValueError(
                        "Las activaciones SAE deben tener shape [Batch, Features]; "
                        f"llego {tuple(act.shape)}."
                    )

                todas_act.append(act)
                todos_bsp.append(bsp)
                f_max = torch.max(f_max, act.max(dim=0).values)
                total_muestras += act.shape[0]

        if total_muestras == 0:
            raise ValueError("El dataloader de calibracion esta vacio.")

        self.f_max = f_max
        todas_act = torch.cat(todas_act, dim=0)   # [N, hidden]
        todos_bsp = torch.cat(todos_bsp, dim=0)   # [N, 50]

        # ---- 1b. Buscar clasificadores de alta precisión ----
        print(f"Buscando clasificadores de alta precision (precision >= {precision_min:.2f})...")
        self.clasificadores = defaultdict(list)  # BSP_j -> [(t, k), ...]
        umbrales = [float(t) for t in umbrales]

        for t in umbrales:
            phi = (todas_act > self.f_max * t).float()  # [N, hidden]
            pred_positivos = phi.sum(dim=0)              # [hidden]
            valid_features = pred_positivos >= min_pred_positivos

            if not torch.any(valid_features):
                continue

            verdaderos_positivos = phi.T @ todos_bsp     # [hidden, 50]
            precision = verdaderos_positivos / pred_positivos.clamp_min(1e-8).view(-1, 1)
            aceptados = (precision >= precision_min) & valid_features.view(-1, 1)

            for feature_idx, bsp_idx in aceptados.nonzero(as_tuple=False).tolist():
                self.clasificadores[int(bsp_idx)].append((t, int(feature_idx)))

        total = sum(len(v) for v in self.clasificadores.values())
        conteos = torch.tensor(
            [len(self.clasificadores.get(j, [])) for j in range(self.NUM_BSP)],
            dtype=torch.int64,
        )
        self.calibracion = {
            "precision_min": precision_min,
            "min_pred_positivos": min_pred_positivos,
            "umbrales": umbrales,
            "total_muestras": total_muestras,
            "total_clasificadores": total,
            "bsp_cubiertos": len(self.clasificadores),
            "clasificadores_por_bsp": conteos,
        }

        print(f"Calibracion completa. {total} pares (BSP, clasificador) encontrados "
              f"para {len(self.clasificadores)} de {self.NUM_BSP} BSPs.")

    def reconstruir(self, dataloader, devolver_detalle=False):
        """
        [PASO 2] Evaluación de reconstrucción sobre el conjunto de test.

        Usa los clasificadores identificados en calibrar() para predecir el
        estado del tablero y calcula el F1 promedio (Ec. 5 del paper).

        Parámetros
        ----------
        dataloader : DataLoader
            Mismo formato que en calibrar(): batches de (activacion_qnn, tablero).

        Retorna
        -------
        float
            Score F1 de reconstrucción del tablero.
        """
        if self.clasificadores is None or self.f_max is None:
            raise RuntimeError("Primero debes llamar a calibrar().")

        self.model.eval()

        todas_pred = []
        todos_bsp = []

        with torch.no_grad():
            for activacion, tablero in dataloader:
                act = self._activaciones(activacion)             # [B, hidden]
                bsp = self._bsps_desde_tablero(tablero).to(self.device)  # [B, 50]
                todos_bsp.append(bsp)

                # Regla OR: predecir 1 si algún clasificador de alta precisión activo
                pred = torch.zeros(act.size(0), self.NUM_BSP).to(self.device)
                for j in range(self.NUM_BSP):
                    for t, k in self.clasificadores.get(j, []):
                        pred[:, j] += (act[:, k] > self.f_max[k] * t).float()

                todas_pred.append((pred > 0).float())

        todas_pred = torch.cat(todas_pred, dim=0).flatten()   # [N*50]
        todos_bsp  = torch.cat(todos_bsp,  dim=0).flatten()   # [N*50]

        metricas = self._metricas_binarias(todas_pred, todos_bsp)
        return metricas if devolver_detalle else metricas["f1"]

    def resumen_clasificadores(self, top_n=10):
        """
        Devuelve diagnosticos de cuantos clasificadores quedaron por BSP.
        """
        if self.clasificadores is None:
            raise RuntimeError("Primero debes llamar a calibrar().")

        rows = []
        for j in range(self.NUM_BSP):
            jugador = "X" if j < 25 else "O"
            pos = j if j < 25 else j - 25
            fila, col = divmod(pos, 5)
            rows.append(
                {
                    "bsp_idx": j,
                    "jugador": jugador,
                    "fila": fila,
                    "col": col,
                    "num_clasificadores": len(self.clasificadores.get(j, [])),
                }
            )

        rows_ordenadas = sorted(rows, key=lambda item: item["num_clasificadores"])
        return {
            "sin_clasificadores": [row for row in rows_ordenadas if row["num_clasificadores"] == 0],
            "menos_cubiertos": rows_ordenadas[:top_n],
            "mas_cubiertos": list(reversed(rows_ordenadas[-top_n:])),
            "todos": rows,
        }

    @staticmethod
    def _f1(pred, target):
        """Calcula F1 binario ignorando casillas vacías (no se penaliza el 0)."""
        return BoardReconstruction._metricas_binarias(pred, target)["f1"]

    @staticmethod
    def _metricas_binarias(pred, target):
        """Calcula precision, recall y F1 binarios."""
        # Solo se evalúan posiciones donde target=1 (paper: "we do not score empty squares")
        tp = (pred * target).sum().item()
        fp = (pred * (1 - target)).sum().item()
        fn = ((1 - pred) * target).sum().item()

        if tp + fp + fn == 0:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "TP": tp, "FP": fp, "FN": fn}

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return {"precision": precision, "recall": recall, "f1": f1, "TP": tp, "FP": fp, "FN": fn}

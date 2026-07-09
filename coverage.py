import torch


class Coverage:
    """
    Implementa Coverage del paper para cualquier conjunto de conceptos binarios.

    Uso recomendado:
        - Para conceptos semanticos: pasar ground truth de TicTacToeConcepts.

    Coverage pregunta: para cada concepto semantico, cual feature SAE y umbral
    obtiene el mejor F1.
    """

    def __init__(self, model, dataloader=None, device="cpu", concept_names=None, nombre="coverage"):
        self.model = model.to(device)
        self.dataloader = dataloader
        self.device = device
        self.num_features = self._infer_num_features(model)
        self.f_max_historico = None
        self.concept_names = concept_names
        self.nombre = nombre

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

    # ------------------------------------------------------------------
    # Extraccion y activaciones SAE
    # ------------------------------------------------------------------

    def _extraer_activacion(self, batch):
        if isinstance(batch, dict):
            for key in ("x", "activacion", "activaciones", "input", "inputs", "data"):
                if key in batch:
                    return batch[key]
            raise ValueError(
                "Batch dict sin entrada. Llaves soportadas: "
                "x, activacion, activaciones, input, inputs, data."
            )

        if isinstance(batch, (tuple, list)):
            if len(batch) == 0:
                raise ValueError("El batch esta vacio.")
            return batch[0]

        return batch

    def _extraer_activacion_y_gt(self, batch):
        if isinstance(batch, dict):
            entrada = None
            ground_truth = None

            for key in ("x", "activacion", "activaciones", "input", "inputs", "data"):
                if key in batch:
                    entrada = batch[key]
                    break

            for key in ("y", "ground_truth", "labels", "targets", "conceptos", "bsp"):
                if key in batch:
                    ground_truth = batch[key]
                    break

            if entrada is None or ground_truth is None:
                raise ValueError(
                    "Batch dict incompleto. Debe incluir entrada y ground truth."
                )
            return entrada, ground_truth

        if isinstance(batch, (tuple, list)):
            if len(batch) < 2:
                raise ValueError("Se esperaba batch con formato (entrada, ground_truth).")
            return batch[0], batch[1]

        raise ValueError("Para calcular metricas, el batch debe incluir entrada y ground truth.")

    def obtener_activacion_actual(self, activacion_x):
        activacion_x = activacion_x.to(self.device)
        with torch.no_grad():
            _, hidden_acts = self.model(activacion_x)
        return hidden_acts

    def obtener_maximo_historico(self, dataloader=None):
        """
        Calcula f_max_i sobre un dataloader de activaciones de entrada al SAE.
        """
        dataloader_calibracion = self.dataloader if dataloader is None else dataloader
        if dataloader_calibracion is None:
            raise ValueError("No se proporciono dataloader para calibrar f_max.")

        self.model.eval()
        maximos = torch.zeros(self.num_features, device=self.device)
        total_muestras = 0

        with torch.no_grad():
            for batch in dataloader_calibracion:
                data = self._extraer_activacion(batch)
                activaciones = self.obtener_activacion_actual(data)
                if activaciones.ndim != 2 or activaciones.shape[1] != self.num_features:
                    raise ValueError(
                        "Las activaciones SAE deben tener shape [Batch, Features]; "
                        f"llego {tuple(activaciones.shape)}."
                    )

                maximos = torch.max(maximos, activaciones.max(dim=0).values)
                total_muestras += activaciones.shape[0]

        if total_muestras == 0:
            raise ValueError("El dataloader de calibracion esta vacio.")

        self.f_max_historico = maximos
        print(f"f_max calibrado con {total_muestras} muestras y {self.num_features} features.")
        return self.f_max_historico

    def binarizacion(self, activacion_x, umbrales):
        """
        Devuelve phi(x) con shape [Batch, Features, Thresholds].
        """
        if self.f_max_historico is None:
            raise ValueError("Primero llama a obtener_maximo_historico().")

        umbrales = torch.as_tensor(umbrales, dtype=torch.float32, device=self.device)
        if umbrales.ndim == 0:
            umbrales = umbrales.reshape(1)
        if umbrales.ndim != 1:
            raise ValueError("umbrales debe ser escalar o vector 1D.")

        activacion_f_x = self.obtener_activacion_actual(activacion_x)
        act_expanded = activacion_f_x.unsqueeze(-1)
        f_max_expanded = self.f_max_historico.view(1, -1, 1)
        t_expanded = umbrales.view(1, 1, -1)
        phi = (act_expanded > t_expanded * f_max_expanded).float()
        return phi, activacion_f_x

    # ------------------------------------------------------------------
    # Coverage
    # ------------------------------------------------------------------

    def _validar_phi_y_gt(self, phi, ground_truth):
        phi = phi.to(self.device).float()
        ground_truth = ground_truth.to(self.device).float()

        if ground_truth.ndim == 1:
            ground_truth = ground_truth.unsqueeze(-1)

        if phi.ndim != 3:
            raise ValueError(f"phi debe tener shape [Batch, Features, Thresholds]; llego {tuple(phi.shape)}.")
        if ground_truth.ndim != 2:
            raise ValueError(
                "ground_truth debe tener shape [Batch, Concepts]; "
                f"llego {tuple(ground_truth.shape)}."
            )
        if phi.shape[0] != ground_truth.shape[0]:
            raise ValueError(
                "La dimension Batch de phi y ground_truth no coincide: "
                f"{phi.shape[0]} vs {ground_truth.shape[0]}."
            )
        if phi.shape[1] != self.num_features:
            raise ValueError(
                f"phi tiene {phi.shape[1]} features, pero el SAE tiene {self.num_features}."
            )

        return phi, ground_truth

    def _calcular_metricas_desde_acumulados(
        self,
        TP,
        total_pred,
        total_real,
        total_muestras,
        devolver_confusion=False,
        ignorar_conceptos_ausentes=False,
    ):
        epsilon = 1e-8

        precision = TP / (total_pred.unsqueeze(-1) + epsilon)
        recall = TP / (total_real.view(1, 1, -1) + epsilon)
        f1_matrix = 2 * precision * recall / (precision + recall + epsilon)

        max_over_thresh = f1_matrix.max(dim=1)
        best_f1_per_feature = max_over_thresh.values
        best_thresh_idx_per_feature = max_over_thresh.indices

        max_over_features = best_f1_per_feature.max(dim=0)
        best_score_per_concept = max_over_features.values
        best_feature_idx_per_concept = max_over_features.indices

        concept_indices = torch.arange(
            best_feature_idx_per_concept.shape[0],
            device=best_feature_idx_per_concept.device,
        )
        best_thresh_per_concept = best_thresh_idx_per_feature[
            best_feature_idx_per_concept,
            concept_indices,
        ]

        conceptos_presentes = total_real > 0
        conceptos_ausentes = (~conceptos_presentes).nonzero(as_tuple=True)[0]
        if ignorar_conceptos_ausentes:
            if not torch.any(conceptos_presentes):
                raise ValueError("No hay conceptos positivos en el dataset.")
            coverage_score = best_score_per_concept[conceptos_presentes].mean().item()
        else:
            coverage_score = best_score_per_concept.mean().item()

        resultado = {
            "coverage_score": coverage_score,
            "best_score_per_concept": best_score_per_concept,
            "best_thresh_per_concept": best_thresh_per_concept,
            "best_feature_idx_per_concept": best_feature_idx_per_concept,
            "conceptos_presentes": conceptos_presentes,
            "conceptos_ausentes": conceptos_ausentes,
            "total_real": total_real,
            "total_muestras": total_muestras,
            "f1_matrix": f1_matrix,
            "precision_matrix": precision,
            "recall_matrix": recall,
        }

        if devolver_confusion:
            FP = total_pred.unsqueeze(-1) - TP
            FN = total_real.view(1, 1, -1) - TP
            total_muestras_tensor = torch.tensor(float(total_muestras), device=self.device, dtype=TP.dtype)
            TN = total_muestras_tensor - TP - FP - FN
            resultado["confusion"] = {
                "TP": TP,
                "FP": FP,
                "FN": FN,
                "TN": TN,
                "total_pred": total_pred,
                "total_real": total_real,
            }

        return resultado

    def calcular_metricas(
        self,
        phi,
        ground_truth,
        devolver_confusion=False,
        ignorar_conceptos_ausentes=False,
    ):
        """
        Calcula Coverage desde tensores ya construidos.

        Retorna un dict con score global, mejor feature/umbral por concepto,
        matrices de precision/recall/F1 y, opcionalmente, conteos de confusion.
        """
        phi, ground_truth = self._validar_phi_y_gt(phi, ground_truth)

        TP = torch.einsum("bft,bc->ftc", phi, ground_truth)
        total_pred = phi.sum(dim=0)
        total_real = ground_truth.sum(dim=0)

        return self._calcular_metricas_desde_acumulados(
            TP=TP,
            total_pred=total_pred,
            total_real=total_real,
            total_muestras=phi.shape[0],
            devolver_confusion=devolver_confusion,
            ignorar_conceptos_ausentes=ignorar_conceptos_ausentes,
        )

    def calcular_metricas_dataset(
        self,
        umbrales,
        dataloader=None,
        devolver_confusion=False,
        ignorar_conceptos_ausentes=False,
    ):
        """
        Calcula Coverage acumulando conteos por batch.
        """
        dataloader_eval = self.dataloader if dataloader is None else dataloader
        if dataloader_eval is None:
            raise ValueError("No se proporciono dataloader para evaluar.")

        self.model.eval()
        TP_acum = None
        total_pred_acum = None
        total_real_acum = None
        total_muestras = 0

        with torch.no_grad():
            for batch in dataloader_eval:
                activacion_x, ground_truth = self._extraer_activacion_y_gt(batch)
                phi_lote, _ = self.binarizacion(activacion_x, umbrales)
                phi_lote, ground_truth = self._validar_phi_y_gt(phi_lote, ground_truth)

                TP_lote = torch.einsum("bft,bc->ftc", phi_lote, ground_truth)
                total_pred_lote = phi_lote.sum(dim=0)
                total_real_lote = ground_truth.sum(dim=0)

                if TP_acum is None:
                    TP_acum = torch.zeros_like(TP_lote)
                    total_pred_acum = torch.zeros_like(total_pred_lote)
                    total_real_acum = torch.zeros_like(total_real_lote)

                TP_acum += TP_lote
                total_pred_acum += total_pred_lote
                total_real_acum += total_real_lote
                total_muestras += phi_lote.shape[0]

        if TP_acum is None:
            raise ValueError("El dataloader de evaluacion esta vacio.")

        return self._calcular_metricas_desde_acumulados(
            TP=TP_acum,
            total_pred=total_pred_acum,
            total_real=total_real_acum,
            total_muestras=total_muestras,
            devolver_confusion=devolver_confusion,
            ignorar_conceptos_ausentes=ignorar_conceptos_ausentes,
        )

    # ------------------------------------------------------------------
    # Diagnostico
    # ------------------------------------------------------------------

    def resumen_detectores(self, resultado, umbrales=None, concept_names=None):
        """
        Devuelve una lista de dicts con el detector elegido por concepto.
        """
        names = concept_names or self.concept_names
        best_features = resultado["best_feature_idx_per_concept"]
        best_thresh_idx = resultado["best_thresh_per_concept"]
        best_f1 = resultado["best_score_per_concept"]
        precision_matrix = resultado["precision_matrix"]
        recall_matrix = resultado["recall_matrix"]
        total_real = resultado["total_real"]

        if umbrales is not None:
            umbrales = torch.as_tensor(umbrales, dtype=torch.float32)

        resumen = []
        for concept_idx in range(best_features.shape[0]):
            feature_idx = int(best_features[concept_idx].item())
            thresh_idx = int(best_thresh_idx[concept_idx].item())
            threshold_value = (
                float(umbrales[thresh_idx].item())
                if umbrales is not None
                else thresh_idx
            )
            name = names[concept_idx] if names is not None and concept_idx < len(names) else f"concepto_{concept_idx}"

            item = {
                "concept_idx": concept_idx,
                "concept_name": name,
                "feature_idx": feature_idx,
                "threshold_idx": thresh_idx,
                "threshold": threshold_value,
                "f1": float(best_f1[concept_idx].item()),
                "precision": float(precision_matrix[feature_idx, thresh_idx, concept_idx].item()),
                "recall": float(recall_matrix[feature_idx, thresh_idx, concept_idx].item()),
                "positivos_reales": int(total_real[concept_idx].item()),
            }

            if "confusion" in resultado:
                confusion = resultado["confusion"]
                item.update(
                    {
                        "TP": float(confusion["TP"][feature_idx, thresh_idx, concept_idx].item()),
                        "FP": float(confusion["FP"][feature_idx, thresh_idx, concept_idx].item()),
                        "FN": float(confusion["FN"][feature_idx, thresh_idx, concept_idx].item()),
                        "TN": float(confusion["TN"][feature_idx, thresh_idx, concept_idx].item()),
                    }
                )

            resumen.append(item)

        return resumen

    def resumen_topk_detectores(
        self,
        resultado,
        umbrales=None,
        top_k=3,
        unique_features=True,
        concept_names=None,
    ):
        """
        Devuelve los top-k detectores por concepto.

        Si unique_features=True, devuelve las mejores features unicas por
        concepto, tomando para cada feature su mejor umbral. Esta opcion es la
        mas util para diagnosticar polisemia.

        Si unique_features=False, devuelve los mejores pares feature-umbral, por
        lo que una misma feature puede aparecer varias veces con umbrales
        distintos.
        """
        names = concept_names or self.concept_names
        f1_matrix = resultado["f1_matrix"]
        precision_matrix = resultado["precision_matrix"]
        recall_matrix = resultado["recall_matrix"]
        total_real = resultado["total_real"]

        if umbrales is not None:
            umbrales = torch.as_tensor(umbrales, dtype=torch.float32)

        num_features, num_thresholds, num_concepts = f1_matrix.shape
        resumen = []

        for concept_idx in range(num_concepts):
            concept_name = (
                names[concept_idx]
                if names is not None and concept_idx < len(names)
                else f"concepto_{concept_idx}"
            )

            if unique_features:
                f1_por_feature_y_umbral = f1_matrix[:, :, concept_idx]
                best_f1_por_feature, best_thresh_por_feature = f1_por_feature_y_umbral.max(dim=1)

                k = min(top_k, num_features)
                top_values, top_features = torch.topk(best_f1_por_feature, k=k)

                for rank in range(k):
                    feature_idx = int(top_features[rank].item())
                    threshold_idx = int(best_thresh_por_feature[feature_idx].item())
                    f1 = float(top_values[rank].item())
                    threshold_value = (
                        float(umbrales[threshold_idx].item())
                        if umbrales is not None
                        else threshold_idx
                    )

                    item = {
                        "concept_idx": concept_idx,
                        "concept_name": concept_name,
                        "rank": rank + 1,
                        "feature_idx": feature_idx,
                        "threshold_idx": threshold_idx,
                        "threshold": threshold_value,
                        "f1": f1,
                        "precision": float(precision_matrix[feature_idx, threshold_idx, concept_idx].item()),
                        "recall": float(recall_matrix[feature_idx, threshold_idx, concept_idx].item()),
                        "positivos_reales": int(total_real[concept_idx].item()),
                        "gap_to_best": float(top_values[0].item() - top_values[rank].item()),
                    }

                    if "confusion" in resultado:
                        confusion = resultado["confusion"]
                        item.update(
                            {
                                "TP": float(confusion["TP"][feature_idx, threshold_idx, concept_idx].item()),
                                "FP": float(confusion["FP"][feature_idx, threshold_idx, concept_idx].item()),
                                "FN": float(confusion["FN"][feature_idx, threshold_idx, concept_idx].item()),
                                "TN": float(confusion["TN"][feature_idx, threshold_idx, concept_idx].item()),
                            }
                        )

                    resumen.append(item)
            else:
                f1_flat = f1_matrix[:, :, concept_idx].reshape(-1)
                k = min(top_k, f1_flat.numel())
                top_values, top_indices = torch.topk(f1_flat, k=k)

                for rank in range(k):
                    flat_idx = int(top_indices[rank].item())
                    feature_idx = flat_idx // num_thresholds
                    threshold_idx = flat_idx % num_thresholds
                    f1 = float(top_values[rank].item())
                    threshold_value = (
                        float(umbrales[threshold_idx].item())
                        if umbrales is not None
                        else threshold_idx
                    )

                    item = {
                        "concept_idx": concept_idx,
                        "concept_name": concept_name,
                        "rank": rank + 1,
                        "feature_idx": feature_idx,
                        "threshold_idx": threshold_idx,
                        "threshold": threshold_value,
                        "f1": f1,
                        "precision": float(precision_matrix[feature_idx, threshold_idx, concept_idx].item()),
                        "recall": float(recall_matrix[feature_idx, threshold_idx, concept_idx].item()),
                        "positivos_reales": int(total_real[concept_idx].item()),
                        "gap_to_best": float(top_values[0].item() - top_values[rank].item()),
                    }

                    if "confusion" in resultado:
                        confusion = resultado["confusion"]
                        item.update(
                            {
                                "TP": float(confusion["TP"][feature_idx, threshold_idx, concept_idx].item()),
                                "FP": float(confusion["FP"][feature_idx, threshold_idx, concept_idx].item()),
                                "FN": float(confusion["FN"][feature_idx, threshold_idx, concept_idx].item()),
                                "TN": float(confusion["TN"][feature_idx, threshold_idx, concept_idx].item()),
                            }
                        )

                    resumen.append(item)

        return resumen

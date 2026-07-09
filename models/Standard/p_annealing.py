from collections import deque
import math

import torch


class PAnnealingScheduler:
    """
    Gestiona p-annealing y el ajuste dinamico de lambda de la Ecuacion 14.

    El scheduler guarda una cola con los ultimos q batches de activaciones SAE
    ya desconectadas del grafo. Cuando p cambia, calcula el mismo termino Lp
    sobre exactamente ese buffer con p_old y p_new, y escala lambda por el ratio
    L_p_old / L_p_new para mantener localmente estable la fuerza del termino de
    sparsity.
    """

    def __init__(
        self,
        *,
        lambda_init: float,
        total_steps: int,
        warmup_steps: int,
        p_start: float = 1.0,
        p_end: float = 0.2,
        calibration_buffer_size: int = 10,
        eps: float = 1e-8,
    ):
        if total_steps <= 0:
            raise ValueError("total_steps debe ser mayor que cero.")
        if warmup_steps < 0:
            raise ValueError("warmup_steps no puede ser negativo.")
        if calibration_buffer_size < 0:
            raise ValueError("calibration_buffer_size no puede ser negativo.")
        if eps <= 0:
            raise ValueError("eps debe ser mayor que cero.")
        if p_start <= 0 or p_end <= 0:
            raise ValueError("p_start y p_end deben ser mayores que cero.")
        if p_end > p_start:
            raise ValueError("p_end debe ser menor o igual que p_start.")

        self.lambda_value = float(lambda_init)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.p_start = float(p_start)
        self.p_end = float(p_end)
        self.eps = float(eps)
        self.current_p = float(p_start)
        self.calibration_buffer = deque(maxlen=int(calibration_buffer_size))

    def p_for_step(self, step: int) -> float:
        """Devuelve el valor programado de p para un batch global."""
        if step < 0:
            raise ValueError("step no puede ser negativo.")
        if step < self.warmup_steps or self.total_steps <= self.warmup_steps:
            return self.p_start

        annealing_steps = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, (step - self.warmup_steps + 1) / annealing_steps)
        return self.p_start + progress * (self.p_end - self.p_start)

    def step(self, step: int) -> tuple[float, float]:
        """
        Actualiza p para el batch actual y calibra lambda justo antes del cambio.

        La calibracion usa solo activaciones ya vistas, por eso debe llamarse
        antes del forward del batch actual y observe(...) despues del forward.
        """
        next_p = self.p_for_step(step)
        if not math.isclose(next_p, self.current_p, rel_tol=0.0, abs_tol=1e-12):
            self._calibrate_lambda(self.current_p, next_p)
            self.current_p = next_p
        return self.current_p, self.lambda_value

    def observe(self, hidden_acts: torch.Tensor) -> None:
        """Agrega un batch reciente de activaciones al buffer de calibracion."""
        if self.calibration_buffer.maxlen == 0:
            return
        self.calibration_buffer.append(hidden_acts.detach().cpu())

    def state_dict(self) -> dict[str, float | int]:
        """Estado liviano util para logging o debugging."""
        return {
            "lambda": self.lambda_value,
            "p": self.current_p,
            "buffer_size": len(self.calibration_buffer),
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
        }

    def _calibrate_lambda(self, p_old: float, p_new: float) -> None:
        if not self.calibration_buffer:
            return

        lp_old = self._buffer_lp_sum(p_old)
        lp_new = self._buffer_lp_sum(p_new)
        self.lambda_value *= lp_old / max(lp_new, self.eps)

    def _buffer_lp_sum(self, p: float) -> float:
        # Ecuacion 14: suma sobre los q batches recientes y todas las features.
        with torch.no_grad():
            total = None
            for hidden_acts in self.calibration_buffer:
                lp_sum = hidden_acts.abs().pow(p).sum()
                total = lp_sum if total is None else total + lp_sum
            if total is None:
                return 0.0
            return float(total.item())

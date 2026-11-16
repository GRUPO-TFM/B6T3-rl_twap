"""Ejercicio 2: seguimiento de una trayectoria TWAP en el simulador de EJ1."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from src.envs.best_execution_env import BestExecutionEnv


@dataclass(frozen=True)
class EpisodeScenario:
    """Día, posición inicial en el libro, horizonte y número de títulos."""

    day: object
    start: int
    steps: int
    volume: int

    def __post_init__(self):
        if not all(isinstance(x, Integral) for x in (self.start, self.steps, self.volume)):
            raise ValueError("La posición inicial, el horizonte y el volumen deben ser enteros.")
        if self.start < 0 or not 1 <= self.volume <= self.steps:
            raise ValueError("Se necesitan 0 <= inicio y 1 <= volumen <= pasos.")


class TwapTrackingEnv(BestExecutionEnv):
    """Mismo estado y acciones que EJ1, con una recompensa de seguimiento.

    Tras cada paso se compara el acumulado con la recta TWAP. La pérdida
    mide cuánto se aleja la acción del mejor error alcanzable en ese paso,
    más un coste pequeño por la distancia absoluta. Este último sigue
    contando hasta el vencimiento aunque ya se haya completado la orden.
    """

    absolute_weight = 0.05

    def __init__(
        self,
        data,
        *,
        scenario=None,
        tracking_scale=1.0,
        pending_penalty=1.0,
        **env_kwargs,
    ):
        self.scenario = scenario
        self.tracking_scale = tracking_scale
        self.pending_penalty = pending_penalty
        super().__init__(data, **env_kwargs)

    def _generate_episode(self):
        if self.scenario is None:
            super()._generate_episode()
            return

        scenario = self.scenario
        data_day = self.data[scenario.day]
        end = scenario.start + scenario.steps
        if scenario.start < self.look_back or end > len(data_day):
            raise ValueError("El escenario no cabe en el libro con el lookback indicado.")

        self.episode_day = scenario.day
        self.episode_bins = scenario.steps
        self.vol_care = scenario.volume
        self.episode_full_len = self.episode_bins + self.look_back
        self.episode_full = data_day.iloc[scenario.start - self.look_back:end]
        self.episode = data_day.iloc[scenario.start:end]
        self._ask = self.episode["ask1"].to_numpy(dtype=float)
        self._bid = self.episode["bid1"].to_numpy(dtype=float)

    def _compute_reward(self, price, vol):
        # El entorno de EJ1 ya ha aplicado la acción, pero aún no ha
        # incrementado state_pos. Al cerrar el bin t el objetivo es Q*t/H.
        target = self.vol_care * (self.state_pos + 1) / self.episode_bins
        previous = self.exec_vol - vol
        error = abs(self.exec_vol - target)
        best_error = min(abs(previous - target), abs(previous + 1 - target))
        excess = error - best_error
        distance = self.absolute_weight * error / self.vol_care
        return -self.tracking_scale * (excess + distance)

    def _compute_done_reward(self):
        pending = self.vol_care - self.exec_vol
        if pending:
            # La orden pendiente se registra para poder distinguirla de lo
            # ejecutado por la política. Su precio no interviene en el premio.
            self.forced_vol, self.forced_price = pending, self._ask[-1]
            return -self.pending_penalty * pending / self.vol_care

        # Si faltan k bins, el error de la orden ya ejecutada sigue siendo
        # (k-1)/H, (k-2)/H, ..., 0. Sumamos esa cola al terminar.
        remaining_steps = self.episode_bins - self.state_pos
        tail_error = remaining_steps * (remaining_steps - 1) / (2 * self.episode_bins)
        return -self.tracking_scale * self.absolute_weight * tail_error

    def tracking_error_curve(self):
        """Desviación firmada como fracción de la orden en cada bin."""
        executed = np.zeros(self.episode_bins)
        executed[:len(self.vol_hist)] = self.vol_hist
        target = np.arange(1, self.episode_bins + 1) / self.episode_bins
        return np.cumsum(executed) / self.vol_care - target

    def episode_summary(self):
        summary = super().episode_summary()
        abs_error = np.abs(self.tracking_error_curve())
        summary["tracking_mae"] = float(abs_error.mean())
        summary["tracking_max_error"] = float(abs_error.max())
        return summary

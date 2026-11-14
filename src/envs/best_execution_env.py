"""Entorno BestExecutionEnv completado (Ejercicio 1).

Parte del esqueleto de `workshop/execution_lab.ipynb`. Cada TODO del
original está resuelto y marcado con "EJ1" en un comentario que explica
la decisión. Los cambios respecto al enunciado van marcados con "EJ1-MEJORA".

Convención temporal de los datos (ver EDA, sección 9.1): la fila con
timestamp t resume el intervalo [t, t+5 s). Su libro es la foto al final
del intervalo y `cumvol` incluye lo negociado dentro de él.
"""
from typing import Optional, Tuple

import numpy as np
import pandas as pd


class BestExecutionEnv:

    def __init__(
        self,
        data: dict,
        look_back: int = 60,
        reward_scale: float = 1e4,
        pending_penalty_bps: float = 50.0,
        block_threshold: Optional[float] = None,
        explore_mode: str = "adaptive",
    ):
        """Simulador del libro de órdenes para ejecutar una orden CARE de compra.

        Input:
            - data: dict {fecha: DataFrame} con el libro agregado cada 5 s.
            - look_back: bins previos al inicio del episodio (features roladas).
            - reward_scale (EJ1-MEJORA): factor de escala de la recompensa.
              1e4 = puntos básicos. La recompensa original es del orden de 1e-4.
            - pending_penalty_bps (EJ1-MEJORA): penalización, en pb sobre el
              total de la orden, por cada 100 % de la orden que quede sin
              ejecutar al acabar el tiempo.
            - block_threshold (EJ1-MEJORA): si se indica, los bins con más
              títulos que este umbral se excluyen del VWAP de mercado. Son
              operaciones de bloque fuera del libro (ver EDA, sección 7).
            - explore_mode (EJ1-MEJORA): "adaptive" (prob. de compra = ritmo
              necesario para completar la orden) o "fixed" (vol_care / bins).
        """
        # Fixed params
        self.data = data
        self.days = list(data.keys())
        self.look_back = look_back
        self.reward_scale = reward_scale
        self.pending_penalty_bps = pending_penalty_bps
        self.block_threshold = block_threshold
        self.explore_mode = explore_mode
        self.episode_bins = None
        self.episode_full_len = None
        self.vol_care = None

        self.actions_fn = {
            0: self._do_nothing,
            1: self._agg_action,
        }

        self.n_actions = len(self.actions_fn)
        self.n_features = self._detect_num_feat()

        # Data variables
        self.episode = None
        self.episode_full = None

        # Env variables
        self.episode_vwap = None
        self.market_ep_vol = None
        self.state_pos = 0
        self.exec_vol = 0
        self.actions_hist = []
        self.algo_vwap_hist = []
        self.market_vwap_hist = []
        self.reward_hist = []
        self.price_hist = []
        self.vol_hist = []

    def _detect_num_feat(self):
        """Detecta el número de variables del estado."""
        self._reset_env_episode_params()
        self._generate_episode()
        self._compute_episode_market_feat()
        s = self.observation_builder()
        return s.shape[0]

    def _reset_env_episode_params(self):
        """Reset del episodio: las variables internas vuelven a su valor inicial."""
        self.episode_full_len = None
        self.episode = None
        self.episode_full = None
        self.episode_vwap = None
        self.market_ep_vol = None
        self.state_pos = 0
        self.algo_vwap = 0
        self.exec_vol = 0
        self.actions_hist = []
        self.algo_vwap_hist = []
        self.market_vwap_hist = []
        self.reward_hist = []
        self.price_hist = []
        self.vol_hist = []
        # EJ1-MEJORA: registro de la ejecución forzada al final del episodio
        self.forced_vol = 0
        self.forced_price = np.nan

    def _generate_episode_params(self):
        """(1) Características de la orden: duración y tamaño CARE."""
        # EJ1: entero uniforme en [400, 600]. high es exclusivo en randint.
        self.episode_bins = int(np.random.randint(400, 601))
        # EJ1: fracción de steps en los que hay que comprar 1 título.
        pct_bins = np.random.uniform(0.075, 0.125)
        # EJ1: títulos de la orden CARE (30–75); int() trunca, como piden los asserts.
        self.vol_care = int(pct_bins * self.episode_bins)

        self.episode_full_len = self.episode_bins + self.look_back

        assert self.episode_bins <= 600
        assert self.episode_bins >= 400
        assert self.vol_care <= int(self.episode_bins * 0.125)
        assert self.vol_care >= int(self.episode_bins * 0.075)
        assert isinstance(self.vol_care, int)

    def _generate_episode(self):
        """(2) Día y hora de inicio del episodio."""
        self._generate_episode_params()

        length_episode = 0
        while length_episode != self.episode_full_len:
            # EJ1: día uniforme entre los disponibles
            selected_day = self.days[np.random.randint(len(self.days))]
            data_day = self.data[selected_day]

            # EJ1: hora de inicio uniforme. EJ1-MEJORA: en vez de muestrear
            # todo el día y rechazar los inicios que no caben, se muestrea solo
            # entre las posiciones válidas [look_back, n - episode_bins]. La
            # distribución es la misma (uniforme sobre los inicios válidos) sin
            # vueltas de bucle perdidas. El bucle se mantiene como salvaguarda.
            n = len(data_day)
            if n < self.episode_full_len:
                continue
            init_time = data_day.index[np.random.randint(self.look_back, n - self.episode_bins + 1)]

            hour_pos = data_day.index.get_loc(init_time)
            initial_position = hour_pos - self.look_back
            final_position = hour_pos + self.episode_bins

            if initial_position < 0:
                continue
            else:
                # EJ1: ventana con look_back y ventana del episodio
                self.episode_full = data_day.iloc[initial_position:final_position]
                self.episode = data_day.iloc[hour_pos:final_position]
                length_episode = self.episode_full.shape[0]

        self.episode_day = selected_day
        # EJ1-MEJORA: arrays numpy cacheados; step() no toca pandas (~20x más rápido)
        self._ask = self.episode["ask1"].to_numpy(dtype=float)
        self._bid = self.episode["bid1"].to_numpy(dtype=float)

    def reset(self) -> np.array:
        """Reinicia el episodio y devuelve la primera observación."""
        self._reset_env_episode_params()
        self._generate_episode()
        self._compute_episode_market_feat()
        return self.observation_builder()

    def observation_builder(self) -> np.array:
        """(3) Observación: [tiempo restante %, volumen restante %].

        EJ1: ambas en [0, 1]. Ya están normalizadas, así que no dependen
        del nivel de precios ni del tamaño de la orden, y la red generaliza
        entre episodios de distinta duración y tamaño.
        """
        time_left = (self.episode_bins - self.state_pos) / self.episode_bins
        vol_left = (self.vol_care - self.exec_vol) / self.vol_care
        obs = np.array([time_left, vol_left])
        return obs

    def _market_volume(self) -> pd.Series:
        """Volumen de mercado por bin (EJ1).

        - diff() de cumvol, con el primer bin a 0: no sabemos qué se negoció
          antes de empezar el episodio.
        - clip(lower=0): cumvol baja en unos pocos bins (correcciones; EDA §4).
        - EJ1-MEJORA: si hay block_threshold, se quitan los bloques fuera del libro.
        """
        v = self.episode["cumvol"].diff().clip(lower=0)
        v.iloc[0] = 0
        if self.block_threshold is not None:
            v = v.where(v <= self.block_threshold, 0)
        return v

    def _compute_episode_market_feat(self) -> Tuple[float, pd.Series]:
        """(4) VWAP y volumen de mercado del episodio completo.

        EJ1: el volumen del bin i se negocia durante [t_i, t_i + 5 s) partiendo
        del libro del bin anterior, así que se valora al mid del bin i-1
        ("mid de cada bin por el volumen del bin siguiente").
        """
        mid = (self.episode["ask1"] + self.episode["bid1"]) / 2
        self.market_ep_vol = self._market_volume()
        cum_vol = self.market_ep_vol.sum()
        mid_v, vol_v = mid.to_numpy(), self.market_ep_vol.to_numpy()
        if cum_vol > 0:
            self.episode_vwap = float((mid_v[:-1] * vol_v[1:]).sum() / cum_vol)
        else:
            # Episodio sin volumen (no ocurre en estos datos): mid medio
            self.episode_vwap = float(mid_v.mean())
        # EJ1-MEJORA: precio y volumen acumulados para el VWAP de mercado
        # incremental en O(1) por step, en vez de recalcularlo desde el inicio.
        self._mkt_p = np.r_[mid_v[0], mid_v[:-1]]
        self._cum_pv = np.cumsum(self._mkt_p * vol_v)
        self._cum_v = np.cumsum(vol_v)
        return self.episode_vwap, self.market_ep_vol

    def _compute_algo_vwap(self) -> float:
        """(8) VWAP del algoritmo hasta el step actual."""
        # EJ1: media de precios ponderada por títulos. NaN si aún no ha comprado nada.
        p_arr = np.asarray(self.price_hist, dtype=float)
        v_arr = np.asarray(self.vol_hist, dtype=float)
        if v_arr.sum() == 0:
            return np.nan
        algo_vwap = float((p_arr * v_arr).sum() / v_arr.sum())
        return algo_vwap

    def _compute_reward(self, price: float, vol: float) -> float:
        """(6) Recompensa de cada acción.

        EJ1: (VWAP mercado − precio) / VWAP mercado. Positivo si compramos por
        debajo del VWAP del episodio.
        EJ1-MEJORA: × 1e4 (pb) y × vol / vol_care. Así el retorno de un episodio
        completo (sin descuento) es exactamente −(slippage de la orden en pb),
        sea cual sea el tamaño de la orden.
        """
        if vol == 0:
            # EJ1: no hacer nada no cuesta ni rinde nada en este step
            return 0.0
        reward = (self.episode_vwap - price) / self.episode_vwap
        return float(reward * self.reward_scale * vol / self.vol_care)

    def _compute_stop_conditions(self) -> Tuple[bool, bool]:
        """(10) Condiciones de parada: (tiempo agotado, orden completada)."""
        is_bins_complete = self.state_pos >= self.episode_bins
        is_ord_complete = self.exec_vol >= self.vol_care
        return is_bins_complete, is_ord_complete

    def _compute_done_reward(self) -> float:
        """(12) Recompensa terminal (free style).

        EJ1: si se acaba el tiempo con títulos pendientes, el bróker tiene que
        completar la orden igualmente. Se ejecuta el resto de golpe al ask del
        último bin (coste real, en la misma escala que el resto de compras)
        más una penalización proporcional a la fracción pendiente: comprar
        todo al final es arriesgado y el cliente no lo quiere.
        Si la orden se completa, la recompensa terminal es 0.
        """
        pending = self.vol_care - self.exec_vol
        if pending <= 0:
            return 0.0
        last_ask = self._ask[-1]
        self.forced_vol, self.forced_price = pending, last_ask
        cost = self._compute_reward(last_ask, pending)
        penalty = self.pending_penalty_bps * pending / self.vol_care
        return cost - penalty

    def _agg_action(self) -> float:
        """(7) Compra agresiva de 1 título al ask1 del bin actual."""
        price = self._ask[self.state_pos]
        self.price_hist.append(price)
        vol = 1
        self.exec_vol += vol
        self.vol_hist.append(vol)
        algo_vwap = self._compute_algo_vwap()
        self.algo_vwap_hist.append(algo_vwap)
        return self._compute_reward(price, vol)

    def _do_nothing(self) -> float:
        """(9) No hacer nada: precio y volumen 0, recompensa 0."""
        price, vol = 0.0, 0
        self.price_hist.append(price)
        self.vol_hist.append(vol)
        algo_vwap = self._compute_algo_vwap()
        self.algo_vwap_hist.append(algo_vwap)
        return self._compute_reward(price, vol)

    def _compute_market_vwap(self) -> float:
        """(5) VWAP del mercado hasta el step actual (incluido)."""
        # EJ1: mismo convenio que el VWAP del episodio (mid del bin anterior
        # × volumen del bin), acumulado hasta state_pos.
        sum_vol = self._cum_v[self.state_pos]
        if sum_vol == 0:
            # Sin volumen todavía: devolvemos el último precio de referencia
            return float(self._mkt_p[self.state_pos])
        return float(self._cum_pv[self.state_pos] / sum_vol)

    def _compute_done(self) -> bool:
        """(11) El episodio termina si se agota el tiempo o se completa la orden."""
        is_bins_complete, is_ord_complete = self._compute_stop_conditions()
        return is_bins_complete or is_ord_complete

    def step(self, action) -> Tuple[np.array, float, bool, dict]:
        """Evalúa la acción, calcula la recompensa y devuelve el nuevo estado."""
        market_vwap = self._compute_market_vwap()

        act_fn = self.actions_fn.get(action)
        if act_fn is None:
            raise ValueError(
                f"Invalid action {action}. Valid actions {self.actions_fn.keys()}"
            )

        reward = act_fn()
        self.actions_hist.append(action)
        self.market_vwap_hist.append(market_vwap)
        self.reward_hist.append(reward)

        self.state_pos += 1

        done = self._compute_done()

        if done:
            reward += self._compute_done_reward()
            return None, reward, done, {}

        observation = self.observation_builder()
        return np.array(observation), reward, done, {}

    def action_sample(self) -> int:
        """(13) Acción aleatoria para la exploración.

        EJ1: Bernoulli(p) sobre {0: esperar, 1: comprar}. Una moneda al 50 %
        compraría la orden en los primeros ~100 steps. Con p fijo =
        vol_care / bins se deja volumen pendiente en ~50 % de los episodios
        (EDA, sección 10).
        EJ1-MEJORA ("adaptive"): p = títulos pendientes / steps restantes, el
        ritmo exacto que hace falta para acabar a tiempo. Explora calendarios
        aleatorios que, en media, completan la orden, sin dejar de visitar
        estados adelantados y retrasados.
        """
        if self.explore_mode == "fixed":
            p = self.vol_care / self.episode_bins
        else:
            pending = self.vol_care - self.exec_vol
            steps_left = self.episode_bins - self.state_pos
            p = min(1.0, pending / max(steps_left, 1))
        action = int(np.random.random() < p)
        return action

    # ------------------------------------------------------------------ informes
    def episode_summary(self) -> dict:
        """EJ1-MEJORA: métricas del episodio terminado, incluida la ejecución forzada."""
        p = np.asarray(self.price_hist, dtype=float)
        v = np.asarray(self.vol_hist, dtype=float)
        pv, vol = (p * v).sum(), v.sum()
        if self.forced_vol:
            pv += self.forced_price * self.forced_vol
            vol += self.forced_vol
        algo_vwap = pv / vol if vol else np.nan
        buys = np.flatnonzero(v > 0)
        mid = (self._ask + self._bid) / 2
        return {
            "day": self.episode_day,
            "start": self.episode.index[0].time(),
            "bins": self.episode_bins,
            "vol_care": self.vol_care,
            "exec_vol": int(self.exec_vol),
            "forced_vol": int(self.forced_vol),
            "completed": self.forced_vol == 0,
            "steps_used": self.state_pos,
            "pct_time_used": self.state_pos / self.episode_bins,
            "algo_vwap": algo_vwap,
            "market_vwap": self.episode_vwap,
            "slippage_bps": 1e4 * (algo_vwap / self.episode_vwap - 1),
            "first_buy_pct": buys[0] / self.episode_bins if len(buys) else np.nan,
            "last_buy_pct": buys[-1] / self.episode_bins if len(buys) else np.nan,
            # tendencia del mercado durante el episodio (mid final vs inicial, pb)
            "drift_bps": 1e4 * (mid[-1] / mid[0] - 1),
        }

    def stats_df(self):
        """Información para el gráfico de resultados de la ejecución.

        EJ1-MEJORA: el original valoraba el volumen de mercado a `ask1`. Aquí se
        usa el mismo precio y volumen que el VWAP del entorno (mid del bin
        anterior y volumen sin bloques), así que el gráfico y la recompensa
        miden lo mismo.
        """
        my_df = pd.DataFrame(
            {"vwap": self.algo_vwap_hist, "vol": self.vol_hist},
            index=list(self.episode.index)[:len(self.algo_vwap_hist)]
        )
        my_df = my_df.reindex(self.episode.index)
        my_df["vol"] = my_df["vol"].fillna(0)
        my_df["vwap"] = my_df["vwap"].ffill()

        v = self.market_ep_vol
        p = pd.Series(self._mkt_p, index=v.index)
        market_vwap = (p * v).cumsum() / v.cumsum()
        market_df = pd.DataFrame({"vwap": market_vwap, "vol": v}, index=v.index)

        mpx = (self.episode["ask1"] + self.episode["bid1"]) / 2
        return my_df, market_df, mpx

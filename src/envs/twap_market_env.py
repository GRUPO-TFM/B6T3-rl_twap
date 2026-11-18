"""Entorno del Ejercicio 4 (idea A): un TWAP que elige el momento de cada compra.

Hereda de `TwapEnv` (Ejercicio 2), que a su vez hereda de `BestExecutionEnv` (Ejercicio 1).
Solo cambia dos piezas, marcadas con "EJ4":

| Pieza       | Ejercicio 2                          | Ejercicio 4 (esta clase)                                |
|-------------|--------------------------------------|---------------------------------------------------------|
| Estado      | (τ, ν)                               | (τ, ν, spread, desequilibrio del libro)                 |
| Recompensa  | −|e|  (distancia al plan, en pp)     | −|e| − λ · c   (c = coste de la compra frente al        |
|             |                                      |                  ask medio de los próximos H steps, pb) |

Todo lo demás (acciones, episodios, final de episodio, exploración, recompensa de cola) es el
del Ejercicio 2. Con λ = 0 el entorno da exactamente la recompensa del Ejercicio 2.

Ampliación (sección 10 del notebook): `extra_features` añade variables opcionales al estado
("vol": volatilidad de 5 min; "ofi": flujo de órdenes de 15 s). Por defecto no se añade ninguna y
el entorno es el del agente final.
"""
import numpy as np
import pandas as pd

from .twap_env import TwapEnv

TICK = 0.005   # tick de Repsol en estos datos (precios de ~15 €)
EXTRA_FEATURES = ("vol", "ofi")
VOL_WINDOW = 60   # steps (5 min): la misma ventana que el look_back del Ejercicio 1
OFI_WINDOW = 3    # steps (15 s)


class TwapMarketEnv(TwapEnv):

    def __init__(self, data: dict, price_weight: float = 0.0, price_window: int = 10,
                 pending_weight: float = 0.0, extra_features: tuple = (), **kwargs):
        """
        Input (además de los de TwapEnv):
            - price_weight (λ): cuántos pp de desviación del plan por step vale 1 pb de precio en
              una compra. λ = 0 es el TWAP del Ejercicio 2; cuanto mayor, más "oportunista".
            - price_window (H): steps del ask medio de referencia (ver `_price_cost`).
            - pending_weight (P): multa al final del episodio por cada pp de la orden sin comprar
              (ver `step`). 0 = sin multa, como en el Ejercicio 2.
            - extra_features: variables adicionales del estado, en este orden: "vol", "ofi"
              (ver `_extra_arrays`). Vacío = el estado de 4 variables del agente final.
        """
        unknown = set(extra_features) - set(EXTRA_FEATURES)
        assert not unknown, f"variables desconocidas: {unknown}"
        self.extra_features = tuple(f for f in EXTRA_FEATURES if f in extra_features)
        self.price_weight = price_weight
        self.price_window = price_window
        self.pending_weight = pending_weight
        self.price_cost_hist = []
        super().__init__(data, **kwargs)

    # ------------------------------------------------------------------ datos del libro
    def _generate_episode(self):
        super()._generate_episode()
        # EJ4: arrays del libro en numpy, como _ask y _bid en el Ejercicio 1 (step() no toca pandas).
        self._vask = self.episode["vask1"].to_numpy(dtype=float)
        self._vbid = self.episode["vbid1"].to_numpy(dtype=float)
        # EJ4: ask medio de los próximos H steps (incluido el actual), precalculado para todo el
        # episodio. Al final del episodio la ventana se recorta a los steps que quedan.
        a, H = self._ask, self.price_window
        csum = np.r_[0.0, np.cumsum(a)]
        idx = np.arange(len(a))
        end = np.minimum(idx + H, len(a))
        self._ask_ref = (csum[end] - csum[idx]) / (end - idx)
        self._extra = self._extra_arrays()

    def _extra_arrays(self) -> np.ndarray:
        """Variables opcionales del estado (sección 10 del notebook), una columna por variable.

        Se calculan con `episode_full`, que incluye los `look_back` steps anteriores al inicio, y
        en el step i solo usan datos hasta el step i incluido (lo que se ve al decidir).
        - "vol": desviación típica de los cambios del mid en los últimos 60 steps (5 min), en
          ticks, recortada a [0, 1] (solo el 1 % de los steps supera 1 tick). No dice hacia dónde
          irá el precio, pero cambia la lectura del libro: con volatilidad alta un spread de 2
          ticks es "normal" y se cierra menos, y el desequilibrio anticipa movimientos mayores.
        - "ofi": flujo de órdenes de Cont, Kukanov y Stoikov (2014) en los últimos 3 steps (15 s):
          volumen que entra en el bid menos volumen que entra en el ask, entre la profundidad
          media, pasado por tanh para dejarlo en [−1, 1]. Es la versión "dinámica" del
          desequilibrio: mide cómo cambia el libro, no cómo está.
        """
        if not self.extra_features:
            return np.zeros((len(self._ask), 0))
        full, lb = self.episode_full, self.look_back
        a, b = full["ask1"].to_numpy(float), full["bid1"].to_numpy(float)
        va, vb = full["vask1"].to_numpy(float), full["vbid1"].to_numpy(float)
        cols = []
        if "vol" in self.extra_features:
            dmid = pd.Series(np.r_[0.0, np.diff((a + b) / 2)] / TICK)
            cols.append(np.minimum(dmid.rolling(VOL_WINDOW).std().to_numpy(), 1.0))
        if "ofi" in self.extra_features:
            e = np.zeros(len(a))
            e[1:] = ((b[1:] >= b[:-1]) * vb[1:] - (b[1:] <= b[:-1]) * vb[:-1]
                     - (a[1:] <= a[:-1]) * va[1:] + (a[1:] >= a[:-1]) * va[:-1])
            depth = pd.Series((va + vb) / 2).rolling(OFI_WINDOW).mean()
            cols.append(np.tanh(pd.Series(e).rolling(OFI_WINDOW).sum() / depth).to_numpy())
        return np.nan_to_num(np.column_stack(cols)[lb:])

    def reset(self):
        self.price_cost_hist = []
        return super().reset()

    # ------------------------------------------------------------------ estado
    def observation_builder(self) -> np.array:
        """[τ, ν, spread, desequilibrio], todas acotadas y sin unidades.

        EJ4: se añaden dos variables del libro en el step actual (el ask al que se compraría):
        - spread: (ticks − 1) / 2, recortado a [0, 1]. 1 tick → 0; 2 ticks → 0,5; 3 o más → 1.
          Con 2 ticks el ask tiende a bajar en los steps siguientes (se cierra el hueco):
          comprar con el spread estrecho es más barato.
        - desequilibrio: (vol. bid − vol. ask) / (vol. bid + vol. ask), en [−1, 1]. Si domina el
          bid, hay más presión compradora y el ask tiende a subir: mejor comprar ya.
        Las dos se eligieron con el análisis de la sección 2 del notebook: son las que anticipan el
        ask de los próximos steps. La tendencia del último minuto no anticipa nada y no se incluye
        (consejos §5: no añadir variables "por meterle más cosas").
        Las dos están normalizadas para que valgan igual en cualquier activo (consejos §5).
        """
        base = super().observation_builder()
        i = min(self.state_pos, len(self._ask) - 1)
        ticks = round((self._ask[i] - self._bid[i]) / TICK)
        spread = min(max(ticks - 1, 0), 2) / 2
        vb, va = self._vbid[i], self._vask[i]
        imb = (vb - va) / (vb + va) if (vb + va) > 0 else 0.0
        return np.r_[base, spread, imb, self._extra[i]]

    # ------------------------------------------------------------------ recompensa
    def _price_cost(self, i: int) -> float:
        """c = coste de comprar en el step i frente al ask medio de los próximos H steps, en pb.

        EJ4: por qué esta referencia y no el VWAP del episodio (la del Ejercicio 1):
        - Es local. El VWAP del episodio depende de cómo se mueva el precio en los próximos minutos,
          que nada del estado anticipa; meterlo en la recompensa añadiría un ruido de ±10–20 pb a
          una señal aprovechable de ~1 pb. Es la "opción válida: VWAP local" del profesor (consejos §7).
        - Compara con el ask, no con el mid: comprar en un momento cualquiera cuesta 0 de media.
          Así no hay un incentivo escondido a comprar menos (y dejar volumen pendiente), solo a
          elegir mejor el momento. Con el mid, cada compra costaría medio spread y el agente
          ganaría "ahorrando compras".
        - H = 10 steps (50 s): el tiempo típico entre dos compras del plan (1/ρ = 8–13 steps). Es la
          ventana en la que el agente puede adelantar o retrasar una compra sin salirse del plan.
        """
        return float((self._ask[i] / self._ask_ref[i] - 1) * 1e4)

    def step(self, action):
        """Recompensa del Ejercicio 2 menos λ veces el coste de la compra de este step.

        EJ4: −|e| − λ·c. Los dos términos están en unidades "de negocio" y comparables en cualquier
        orden y activo: pp de la orden y pb de precio (por eso el Ejercicio 2 usó pp). λ es el
        cambio que el cliente acepta: cuántos pp de desviación del plan durante un step paga por
        1 pb de mejora en una compra. Es la "ponderación de subobjetivos" del profesor, y con ella
        salen los perfiles conservador (λ pequeño) y agresivo (λ grande).
        La distancia al plan crece con lo lejos que esté el agente (Ejercicio 2, §2.5): es el freno
        que impide que la búsqueda de precio lo aleje demasiado.
        """
        i = self.state_pos
        cost = self._price_cost(i) if action == 1 else 0.0
        obs, reward, done, info = super().step(action)
        self.price_cost_hist.append(cost)
        reward -= self.price_weight * cost
        # EJ4 (idea B, primera parte): multa por lo que quede sin comprar al acabar el tiempo.
        # En el Ejercicio 2 no hacía falta: ir retrasado ya se pagaba en cada step y el agente
        # nunca tenía motivo para retrasarse. Ahora sí lo tiene (esperar un precio mejor), y al
        # final del episodio esperar sale casi gratis: quedan pocos steps para pagar el retraso y
        # el resto se compra a la fuerza sin coste de precio en la recompensa. Sin multa, el agente
        # aprende a dejar títulos pendientes (sección 3 del notebook).
        if info["truncated"]:
            reward -= self.pending_weight * 100 * (self.vol_care - self.exec_vol) / self.vol_care
        info["price_cost"] = cost
        return obs, reward, done, info

    # ------------------------------------------------------------------ informes
    def episode_summary(self) -> dict:
        """Métricas del Ejercicio 2 más el coste medio de las compras frente al ask local (pb)."""
        out = super().episode_summary()
        buys = [c for c, v in zip(self.price_cost_hist, self.vol_hist) if v > 0]
        out["price_cost_bps"] = float(np.mean(buys)) if buys else np.nan
        return out

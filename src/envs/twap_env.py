"""Entorno del Ejercicio 2: replicar un TWAP mediante la recompensa.

Hereda de `BestExecutionEnv` (Ejercicio 1) y solo cambia lo imprescindible.
Cada cambio va marcado con "EJ2" y un comentario que lo justifica.

| Pieza                  | Ejercicio 1                         | Ejercicio 2 (esta clase)                        |
|------------------------|-------------------------------------|-------------------------------------------------|
| Estado                 | [tiempo restante, volumen restante] | igual                                           |
| Acciones               | 0 esperar, 1 comprar 1 título       | igual                                           |
| Episodio (día, hora,   | aleatorios                          | igual                                           |
|   duración, tamaño)    |                                     |                                                 |
| Recompensa por step    | coste de la compra frente al VWAP   | −|desviación respecto al plan TWAP| en pp       |
| Recompensa final       | coste del resto + 50 pb × pendiente | lo que costaría el resto del horizonte          |
| Exploración            | p = pendientes / steps restantes    | igual                                           |

Notación (la del notebook):
    N  = steps del episodio (400–600)          V = títulos de la orden (30–75)
    ρ  = V / N  (ritmo del plan, 0,075–0,125)  t = steps transcurridos (state_pos)
    x  = títulos comprados
    d  = x − ρ·t   desviación en títulos: > 0 adelantado, < 0 retrasado.
    e  = 100·d / V desviación en puntos porcentuales (pp) de la orden.
Con el estado (τ, ν) = (tiempo restante, volumen restante) se cumple e = 100·(τ − ν):
la diagonal ν = τ es exactamente "ir según el plan".
"""
import numpy as np

from .best_execution_env import BestExecutionEnv


class TwapEnv(BestExecutionEnv):

    def __init__(self, data: dict, gamma: float = 0.5, tail_reward: bool = True, **kwargs):
        """
        Input (además de los de BestExecutionEnv):
            - gamma: el mismo γ del agente. Solo se usa para valorar los steps que
              quedan cuando la orden se completa antes de tiempo (ver `_tail_reward`).
            - tail_reward: cobrar el resto del horizonte al completar la orden antes de
              tiempo. Solo se desactiva en el experimento que muestra por qué hace falta.
        """
        # EJ2: no se toca el estado, las acciones, la exploración ni la generación de
        # episodios. Para replicar un TWAP basta con el tiempo y el volumen restantes
        # (consejos §5), y reutilizarlos permite comparar con el Ejercicio 1 cambiando
        # solo la recompensa.
        self.gamma = gamma
        self.tail_reward = tail_reward
        self.rho = None
        self.dev_hist = []
        super().__init__(data, **kwargs)

    # ------------------------------------------------------------------ episodio
    def reset(self) -> np.array:
        obs = super().reset()
        # EJ2: ritmo del plan. Con N = 500 y V = 50, ρ = 0,1: una compra cada 10 steps.
        self.rho = self.vol_care / self.episode_bins
        self.dev_hist = []
        return obs

    def deviation(self) -> float:
        """d = x − ρ·t, en títulos, con t = steps ya transcurridos."""
        return self.exec_vol - self.rho * self.state_pos

    def to_pp(self, d):
        """Títulos → puntos porcentuales de la orden: e = 100·d / V."""
        return 100.0 * np.asarray(d, dtype=float) / self.vol_care

    # ------------------------------------------------------------------ recompensa
    def step(self, action):
        """Mueve el entorno igual que en el Ejercicio 1 y sustituye la recompensa.

        EJ2: la recompensa es −|e|, la desviación respecto al plan en puntos
        porcentuales de la orden, medida DESPUÉS de la acción (el step ya ha avanzado):
        - Después: el efecto de comprar se ve en la recompensa del mismo step. Si se
          midiera antes, llegaría un step tarde y el agente tendría que atribuirla hacia
          atrás. Lo inmediato es mucho más fácil de aprender.
        - En % de la orden y no en títulos:
            · Es función del estado que ve la red: |e| = 100·|τ − ν|. En títulos sería
              V·|τ − ν|, y V no está en el estado: la misma situación recibiría
              recompensas distintas según el tamaño de la orden.
            · Vale igual para cualquier orden y activo (consejos §5: normalizar "para que
              valga igual en cualquier activo u orden"). La mecánica sigue en títulos (se
              compra 1 título por step); lo que se normaliza es el objetivo.
            · Prepara el Ejercicio 4: el slippage se mide en pb (unidad relativa) y el
              volumen pendiente como fracción de la orden. Con el seguimiento en pp, los
              tres términos son comparables en cualquier orden sin recalibrar pesos.
          El precio a pagar: el diente de sierra inevitable de comprar de 1 en 1
          (≈ 0,25 títulos) cuesta 0,8 pp en una orden de 30 títulos y 0,3 pp en una de 75.
          No cambia la mejor acción de ningún step (V es fijo dentro del episodio).
        - Factor 100 (pp): yendo bien, |e| ≈ 0,3–0,8 por step. Recompensas de orden 1,
          como recomienda el profesor.
        - Valor absoluto (penalización que crece con la distancia): castiga igual
          adelantarse que retrasarse, y estar lejos del plan cuesta más que estar cerca.
          Es el freno que hará falta en el Ejercicio 4, cuando el agente se desvíe a
          propósito para buscar precio. Tampoco hace falta un término separado para
          "completar la orden": lo pendiente ya es e < 0.
        - Sin banda de tolerancia: si dentro de ±1 título no se penalizara nada, todos los
          momentos de compra dentro de la banda valdrían lo mismo y el agente compraría
          de forma irregular (la misma indiferencia que en el Ejercicio 1).
        - No se compara la acción con la que habría tomado el TWAP (recompensa
          "diferencial"): eso le daría al agente la respuesta en cada step y no crece
          con la distancia al plan. Ver la sección 2 del notebook.
        Con esta recompensa, la mejor decisión de cada step es comprar si eso deja la
        posición más cerca del plan (d < −0,5 títulos antes de comprar): un TWAP que
        redondea el plan. El precio no aparece en ningún sitio.
        """
        # El padre ejecuta la acción, avanza el reloj, comprueba el final y lleva los
        # registros de precios para los gráficos. Su recompensa (coste en pb) se descarta.
        obs, _, done, info = super().step(action)
        d = self.deviation()
        self.dev_hist.append(d)
        reward = -abs(float(self.to_pp(d)))

        terminated = self.exec_vol >= self.vol_care            # orden completada
        truncated = done and not terminated                    # se acabó el tiempo
        if terminated and self.tail_reward:
            reward += self._tail_reward()
        info = {"d": d, "terminated": terminated, "truncated": truncated}
        return obs, reward, done, info

    def _tail_reward(self) -> float:
        """Recompensa de los steps que quedan cuando la orden se completa antes del final.

        EJ2 (la observación de Diego): con penalizaciones en cada step, terminar el
        episodio es un premio en sí mismo, porque se dejan de pagar. Sin este término,
        completar la orden antes de tiempo sería una forma de "escapar" del plan.

        Si la orden se completa en t, en los steps que faltan ya no se compra nada y la
        desviación es conocida: d_k = V − ρ·k, para k = t+1 … N. Se cobra aquí su suma
        descontada con el mismo γ del agente. Así, terminar ahora vale exactamente lo
        mismo que seguir hasta el final sin hacer nada: el final del episodio no premia
        ni castiga por sí mismo.
        """
        k = np.arange(self.state_pos + 1, self.episode_bins + 1)
        if k.size == 0:
            return 0.0
        e = self.to_pp(self.vol_care - self.rho * k)
        disc = self.gamma ** np.arange(1, k.size + 1)
        return float(-(disc * np.abs(e)).sum())

    def _compute_done_reward(self) -> float:
        """Final por tiempo con títulos pendientes (truncated).

        EJ2: se registra la compra forzada del resto al último ask (como en el Ejercicio 1)
        para que el slippage del informe sea el de la orden completa, pero no se añade
        ninguna recompensa extra:
        - El step final ya cobra |e| = % pendiente (en t = N el plan es el 100 %).
        - Para llegar ahí el agente ha ido retrasado muchos steps, y cada uno ya ha pagado
          su desviación. Una multa adicional sería contar dos veces lo mismo.
        El tiempo está en el estado (τ), así que este final es parte real del problema y
        no un corte artificial. Por eso el agente puede tratarlo como terminal (sin
        bootstrapping desde el estado siguiente), igual que la orden completada.
        """
        pending = self.vol_care - self.exec_vol
        if pending > 0:
            self.forced_vol, self.forced_price = pending, self._ask[-1]
        return 0.0

    # ------------------------------------------------------------------ informes
    def episode_summary(self) -> dict:
        """Métricas del Ejercicio 1 más métricas de seguimiento del plan.

        EJ2: métricas de comportamiento que no dependen de la recompensa, para comparar
        agentes con cualquier recompensa (también el TWAP y el agente del Ejercicio 1):
        - mean_abs_dev_pp / max_abs_dev_pp: |e| medio y máximo en pp de la orden, sobre
          TODO el horizonte N (si la orden se completa antes, los steps que faltan
          cuentan con d = V − ρ·k). Métrica principal (la misma unidad que la recompensa).
        - mean_abs_dev / max_abs_dev: lo mismo en títulos, para verlo en el gráfico.
        - spacing_mean / spacing_cv: separación media entre compras y su coeficiente de
          variación. Un TWAP compra cada 1/ρ steps con CV pequeño. Las ráfagas y pausas
          suben el CV aunque la media cuadre.
        """
        out = super().episode_summary()
        v = np.asarray(self.vol_hist, dtype=float)
        x = np.cumsum(v)                                          # comprado tras cada step
        k = np.arange(1, self.episode_bins + 1)
        x_full = np.r_[x, np.full(self.episode_bins - len(x), x[-1] if len(x) else 0.0)]
        d = x_full - self.rho * k
        e = self.to_pp(d)
        buys = np.flatnonzero(v > 0)
        gaps = np.diff(buys)
        out.update({
            "rho": self.rho,
            "plan_spacing": 1 / self.rho,
            "mean_abs_dev_pp": float(np.abs(e).mean()),
            "max_abs_dev_pp": float(np.abs(e).max()),
            "mean_abs_dev": float(np.abs(d).mean()),
            "max_abs_dev": float(np.abs(d).max()),
            "n_buys": int(len(buys)),
            "spacing_mean": float(gaps.mean()) if len(gaps) else np.nan,
            "spacing_cv": float(gaps.std() / gaps.mean()) if len(gaps) > 1 else np.nan,
        })
        return out

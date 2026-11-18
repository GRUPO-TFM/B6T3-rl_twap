"""Políticas de referencia del Ejercicio 4.

- `Ej2Agent`: el agente del Ejercicio 2 (pesos publicados) dentro del entorno del Ejercicio 4. Solo
  mira (τ, ν), las dos primeras variables del estado, así que decide exactamente igual que en el
  Ejercicio 2. Sirve para medir qué aporta añadir el libro y el término de precio.
- `OpportunisticTWAP`: una regla escrita a mano con la misma información que el agente. Sirve para
  responder "¿hacía falta RL para esto?" (consejos §2: "no todo tiene que ser IA").
"""
import numpy as np

from src.agents.baselines import TWAP


class Ej2Agent:
    """Envuelve un agente de 2 variables para que actúe con el estado de 4 variables."""

    def __init__(self, agent):
        self.agent = agent

    def act(self, s):
        return self.agent.act(np.asarray(s)[:2])

    def set_trainable(self, train=False):
        self.agent.set_trainable(train)


class OpportunisticTWAP(TWAP):
    """TWAP de redondeo con una ventana de 1 título para elegir el momento.

    Con d = desviación respecto al plan si espera (en títulos, como en `RoundTWAP`):
    - d < −1: compra siempre. Ir más de 1 título por detrás no compensa ningún precio.
    - −1 ≤ d < 0 (algo retrasado): compra solo si el libro anticipa que el ask va a subir:
      spread de 1 tick y más volumen en el bid que en el ask (desequilibrio > 0).
    - d ≥ 0 (al día o adelantado): espera.
    - Además, si quedan tantos títulos como steps, compra: la orden tiene que completarse.
    Las dos condiciones de libro salen directamente del análisis de la sección 2 del notebook. Los
    umbrales (1 título, desequilibrio 0) son redondos a propósito: no se han optimizado.
    """

    def act(self, s):
        env = self.env
        d_wait = env.exec_vol - env.rho * (env.state_pos + 1)
        spread, imb = s[2], s[3]
        if env.vol_care - env.exec_vol >= env.episode_bins - env.state_pos:
            return 1
        if d_wait < -1:
            return 1
        if d_wait < 0 and spread == 0 and imb > 0:
            return 1
        return 0

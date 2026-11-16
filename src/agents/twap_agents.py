"""Agentes del Ejercicio 2.

- `TwapDDQNAgent`: el DDQN del Ejercicio 1 (misma red, Double DQN, CER, inferencia en
  numpy) sin la compra forzada del primer step.
- `RoundTWAP`: referencia teórica. Es la política óptima de la recompensa del
  Ejercicio 2 (comprar si eso deja la posición más cerca del plan). Sirve para saber
  cuánto le falta al agente para el máximo posible.
El TWAP del enunciado ("compra si ν > τ") es la clase `TWAP` de `baselines.py`.
"""
import numpy as np

from src.agents.baselines import FastDDQNAgent, TWAP


class TwapDDQNAgent(FastDDQNAgent):
    """FastDDQNAgent sin `if state_pos == 0: return 1`.

    EJ2: el `act()` del taller compra siempre en el primer step, decida lo que decida la
    red. Aquí se quita por dos motivos:
    - Todo lo que se vea en los gráficos debe venir de la recompensa. Con la compra
      forzada, el agente empieza 1 título adelantado y el volumen acumulado tiene un
      escalón inicial que no ha decidido él.
    - Todos los episodios empiezan en el mismo estado (1, 1). Con la compra forzada,
      el buffer se llena de copias de (s0, comprar) y Q(s0, esperar) no se entrena nunca.
    El resto (ε-greedy con `env.action_sample()` para explorar) es igual que en el taller.
    """

    def act(self, s):
        if self._trainable and np.random.rand() <= self.epsilon:
            return self.env.action_sample()
        return self._act_no_explore(s)


class RoundTWAP(TWAP):
    """TWAP que redondea el plan: compra si |d + 1| < |d|, es decir, si d < −0,5.

    d se calcula como lo hace la recompensa: después de la acción, con el reloj ya
    avanzado un step. Es la política greedy de −|e| = −100·|d|/V (V es fijo en el
    episodio, así que da igual medir en títulos o en pp) y, como el redondeo del plan
    nunca sube más de 1 título por step (ρ < 1), también es la óptima para cualquier γ.
    No es un agente que se pueda desplegar con solo (τ, ν): usa ρ del entorno. Es una
    vara de medir, no un competidor.
    """

    def act(self, s):
        env = self.env
        d_wait = env.exec_vol - env.rho * (env.state_pos + 1)
        return int(abs(d_wait + 1) < abs(d_wait))

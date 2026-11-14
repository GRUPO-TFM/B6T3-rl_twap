"""Agentes del Ejercicio 1: TWAP determinista, agente aleatorio y DDQN acelerado.

Todos respetan la interfaz de `DDQNAgent` (act, experience, learn, set_trainable…),
así que los bucles del notebook del taller funcionan igual con cualquiera.
"""
import os

os.environ["KERAS_BACKEND"] = "tensorflow"  # antes de importar Keras (ver ej1.py)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np

from src.agents.dqn import DDQNAgent


class FastDDQNAgent(DDQNAgent):
    """DDQNAgent con la inferencia en numpy (EJ1-MEJORA).

    La red, el optimizador, el Double DQN y el `learn()` son los del taller.
    Lo único que cambia es `getQs`: en Keras 3 una llamada `model(s)` para una
    sola observación cuesta ~4 ms de sobrecoste, y el agente la hace en cada step.
    Aquí se guarda una copia numpy de los pesos (se refresca tras cada
    `train_on_batch` y cada `update_target`) y el forward de 3 capas densas se
    calcula en microsegundos. El resultado es idéntico (se comprueba en el notebook).
    """

    def __init__(self, *args, **kwargs):
        self._np_weights = {}
        super().__init__(*args, **kwargs)
        self._refresh(self.primary_model)
        self._refresh(self.target_model)

    def _refresh(self, model):
        self._np_weights[id(model)] = [w.astype(np.float64) for w in model.get_weights()]

    def getQs(self, s, model):
        s = np.asarray(s, dtype=np.float64)
        if s.size == 0:
            return np.zeros((0, self.na))
        w1, b1, w2, b2, w3, b3 = self._np_weights[id(model)]
        h = np.maximum(s @ w1 + b1, 0.0)
        h = np.maximum(h @ w2 + b2, 0.0)
        return h @ w3 + b3

    def getQs_keras(self, s, model):
        """Inferencia original de Keras, para comprobar que coinciden."""
        return DDQNAgent.getQs(s, model)

    def learn(self):
        loss = super().learn()
        self._refresh(self.primary_model)
        return float(np.mean(loss))

    def update_target(self):
        super().update_target()
        if hasattr(self, "_np_weights"):
            self._refresh(self.target_model)


class TWAP(DDQNAgent):
    """TWAP determinista sobre el estado s = [tiempo restante, volumen restante].

    Compra 1 título cuando la fracción ejecutada va por detrás de la fracción
    de tiempo transcurrido:  1 − vol_left < 1 − time_left  ⇔  vol_left > time_left.
    Reparte la orden en compras equiespaciadas y la completa como muy tarde en
    el último step. No necesita red, así que no se construye ninguna.
    """

    def __init__(self, env):
        self.env = env
        self.na = env.n_actions
        self.n_features = env.n_features
        self.epsilon = 0.0
        self.gamma = 1.0
        self._trainable = False

    def act(self, s):  # [T, V]
        time_left, vol_left = s[0], s[1]
        a = int(vol_left > time_left)
        return a


class RandomAgent(TWAP):
    """Agente que solo explora: usa `env.action_sample()` en cada step."""

    def act(self, s):
        return self.env.action_sample()

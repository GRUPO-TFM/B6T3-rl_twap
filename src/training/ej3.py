"""Ejercicio 3: epsilon guiado por la evaluación de la política.

Parte del ejercicio 2 sin tocarlo: mismo entorno, mismo Double DQN y misma
configuración. Solo cambia de dónde sale epsilon.

    Plan fijo (ejercicio 2):  epsilon baja una cantidad fija por episodio.
    Adaptativo (ejercicio 3): cada `eval_every` episodios se pausa la
        exploración, se mide la política en un conjunto fijo de órdenes y
        epsilon se recalcula a partir de esa medida. El número de episodio
        no interviene.

Hay dos versiones del ejercicio 2 en el repositorio y las dos usan el mismo
nombre de fichero (`src/training/ej2.py`). Este módulo funciona con
cualquiera: detecta cuál está presente y usa su entorno, su agente, su
configuración y su conjunto de órdenes de evaluación (ver `Ej2Titulos` y
`Ej2PuntosPorcentuales`). La regla de epsilon es la misma en los dos casos.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import multiprocessing as mp
from pathlib import Path

if __name__ == "__main__":
    import os

    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd

from src.agents.baselines import TWAP
from src.training import ej2
from src.training.ej1 import fill_buffer, set_seeds, train


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "ejercicios" / "resultados" / "ej3"
SEEDS = (42, 84, 126, 168, 210)
MODES = ("fijo", "adaptativo")
PENDING_WEIGHT = .25  # peso del volumen pendiente (pp) en la puntuación


class Ej2Titulos:
    """Ejercicio 2 con recompensa en títulos (`TwapTrackingEnv`, rama codex/ej2-twap).

    Usa la configuración elegida allí (γ = 0,90, buffer de 24.000) y su panel
    de 12 órdenes de calibración.
    """

    name = "recompensa en títulos"

    def __init__(self):
        base = ej2.BASE
        self.cfg = {**base, "gamma": .90, "buffer_size": 24_000}
        self.episodes = base["episodes"]
        self.eval_every = 4
        self.explore_frac = .65
        self.min_epsilon = base["min_epsilon"]
        self.learn_after = base["learn_after"]
        self.update_target_after = base["update_target_after"]
        self.warmup_steps = self.cfg["buffer_size"]
        self.eval_orders = 12

    def load_data(self):
        return ej2.load_data()

    def make(self, data):
        env = ej2._make_env(data)
        self._scenarios = ej2._panel(data, 801, self.eval_orders)
        return env, ej2._make_agent(env, self.cfg)

    def rollouts(self, data, env, agent):
        """MAE (pp) y volumen pendiente (pp) de cada orden del panel."""
        rows = pd.DataFrame(ej2._rollout(data, case, agent)[0] for case in self._scenarios)
        agent.env = env  # _rollout deja al agente apuntando a otro entorno
        return rows["tracking_mae_pct"], 100 - rows["final_fill_pct"]


class Ej2PuntosPorcentuales:
    """Ejercicio 2 con recompensa en pp de la orden (`TwapEnv`, rama ej2-twap-recompensa-pp).

    Usa su configuración base (γ = 0,5, buffer de 50.000, 300 episodios) y sus
    20 órdenes fijas de la curva de evaluación.
    """

    name = "recompensa en pp de la orden"

    def __init__(self):
        base = ej2.BASE
        self.cfg = dict(base)
        self.episodes = base["nepisodes"]
        self.eval_every = base["eval_every"]
        self.explore_frac = base["explore_frac"]
        self.min_epsilon = base["min_epsilon"]
        self.learn_after = base["learn_after"]
        self.update_target_after = 10 * base["learn_after"]
        self.warmup_steps = base["warmup_steps"]
        self.eval_orders = base["n_eval_curve"]

    def load_data(self):
        return pd.read_pickle(self.cfg["data_path"])["train"]

    def make(self, data):
        env = ej2.make_env(data, self.cfg)
        return env, ej2.make_agent(env, self.cfg)

    def rollouts(self, data, env, agent):
        agent.env = env
        rows = ej2.greedy_eval(agent, env, self.eval_orders, seed=4242)
        return rows["mean_abs_dev_pp"], 100 * (1 - rows["exec_vol"] / rows["vol_care"])


# La versión en títulos define `_panel`; la versión en pp define `greedy_eval`.
EJ2 = Ej2Titulos() if hasattr(ej2, "_panel") else Ej2PuntosPorcentuales()


class NeverBuy(TWAP):
    """Política que nunca compra: el peor resultado posible, igual en todas las semillas."""

    def act(self, s):
        return 0


def load_data():
    return EJ2.load_data()


def score_policy(data, env, agent):
    """Mide una política sin exploración en las órdenes fijas de evaluación.

    Devuelve la puntuación (MAE frente a la diagonal más 0,25 por cada punto
    porcentual de volumen pendiente), el MAE y el porcentaje de órdenes
    completadas. Cuanto más baja la puntuación, mejor.
    """
    mae, pending = EJ2.rollouts(data, env, agent)
    score = float(mae.mean() + PENDING_WEIGHT * pending.mean())
    return score, float(mae.mean()), float(100 * (pending == 0).mean())


def progress(score, start, target):
    """Fracción del camino recorrido entre no comprar nunca y el TWAP.

    0 = la política puntúa igual que no comprar nunca.
    1 = puntúa igual (o mejor) que el TWAP determinista.

    El inicio es una política fija y no la red recién inicializada, porque
    esta depende de la semilla: a veces sale bastante buena por azar, y
    entonces epsilon no baja hasta que el entrenamiento supera esa marca.

    Se mide en escala logarítmica porque la puntuación recorre dos órdenes de
    magnitud (de ~70 a ~1). En escala lineal, un error de 8 pp ya contaría
    como un 90 % de progreso aunque sea nueve veces peor que el TWAP. Con
    logaritmos, dividir el error entre dos aporta siempre el mismo progreso.
    """
    if start <= target:
        return 1.
    return float(np.clip(np.log(start / score) / np.log(start / target), 0., 1.))


def epsilon_from_progress(p, min_epsilon):
    """Epsilon baja en proporción al progreso y nunca llega a cero."""
    return min_epsilon + (1. - min_epsilon) * (1. - p)


def run_trial(mode, seed, data, episodes=None):
    """Entrena una semilla con el plan fijo o con el epsilon adaptativo."""
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.config.experimental.enable_op_determinism()
    set_seeds(seed)
    episodes = episodes or EJ2.episodes
    env, agent = EJ2.make(data)
    fill_buffer(agent, env, EJ2.warmup_steps)

    # Referencias de la regla: el benchmark y la peor política posible.
    target = score_policy(data, env, TWAP(env))[0]
    start = score_policy(data, env, NeverBuy(env))[0]
    score, mae, complete = score_policy(data, env, agent)  # red sin entrenar
    rows = [{
        "episode": 0, "epsilon": np.nan, "score": score, "mae": mae,
        "complete_pct": complete, "progress": progress(score, start, target),
    }]
    fixed_decay = (1 - EJ2.min_epsilon) / (EJ2.episodes * EJ2.explore_frac)
    agent.epsilon = 1.

    for offset in range(0, episodes, EJ2.eval_every):
        block = min(EJ2.eval_every, episodes - offset)
        # Adaptativo: epsilon constante dentro del bloque (decay = 0).
        decay = fixed_decay if mode == "fijo" else 0.
        history = train(
            agent, env, block, decay, EJ2.min_epsilon,
            EJ2.learn_after, EJ2.update_target_after, verbose=False,
        )
        score, mae, complete = score_policy(data, env, agent)
        p = progress(score, start, target)
        rows.append({
            "episode": offset + block, "epsilon": float(history["epsilon"].mean()),
            "score": score, "mae": mae, "complete_pct": complete, "progress": p,
        })
        if mode == "adaptativo":
            # Se usa la última medida, no la mejor: si la política empeora,
            # el progreso cae y la exploración vuelve a subir.
            agent.epsilon = epsilon_from_progress(p, EJ2.min_epsilon)
        print(
            f"{mode} semilla {seed}, ep {offset + block}: MAE {mae:.2f} pp, "
            f"completas {complete:.0f} %, progreso {p:.2f}", flush=True,
        )

    return pd.DataFrame(rows).assign(
        mode=mode, seed=seed, twap_score=target, start_score=start, ej2=EJ2.name,
    )


def run_experiment(data, results_dir=RESULTS_DIR, workers=1):
    """Entrena las dos reglas con las mismas semillas y guarda las evaluaciones."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    trials = [(mode, seed) for seed in SEEDS for mode in MODES]
    modes, seeds = zip(*trials)
    if workers == 1:
        runs = [run_trial(mode, seed, data) for mode, seed in trials]
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            runs = list(pool.map(run_trial, modes, seeds, repeat(data)))
    evaluations = pd.concat(runs, ignore_index=True)
    evaluations.to_csv(results_dir / "evaluations.csv", index=False)
    return evaluations


def summarize(evaluations):
    """Resumen por regla y semilla para la tabla del notebook."""
    rows = []
    for (mode, seed), run in evaluations.groupby(["mode", "seed"], sort=False):
        target = run["twap_score"].iloc[0]
        reached = run.loc[(run["episode"] > 0) & (run["score"] <= target), "episode"]
        trained = run.loc[run["episode"] > 0]
        rows.append({
            "regla": mode, "semilla": seed,
            "primer episodio ≤ TWAP": int(reached.iloc[0]) if len(reached) else np.nan,
            "epsilon medio": trained["epsilon"].mean(),
            "mejor MAE (pp)": trained["mae"].min(),
            "MAE final (pp)": trained["mae"].iloc[-1],
            "MAE medio últimas 6 eval. (pp)": trained["mae"].tail(6).mean(),
            "completas al final (%)": trained["complete_pct"].iloc[-1],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(summarize(run_experiment(load_data(), workers=args.workers)).to_string(index=False))

"""Ejercicio 3: epsilon guiado por la evaluación de la política.

Parte del ejercicio 2 sin tocarlo: mismo entorno (`TwapEnv`), mismo Double DQN,
misma recompensa y misma configuración (`ej2.BASE`). Solo cambia de dónde sale
epsilon.

    Plan fijo (ejercicio 2):  epsilon baja una cantidad fija por episodio.
    Adaptativo (ejercicio 3): cada `EVAL_EVERY` episodios se pausa la
        exploración, se mide la política en un conjunto fijo de órdenes y
        epsilon se recalcula a partir de esa medida. El número de episodio
        no interviene.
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

# Todo lo demás sale del ejercicio 2, para que la única diferencia sea epsilon.
CFG = ej2.BASE                              # γ = 0,5, buffer de 50.000, ...
EPISODES = CFG["nepisodes"]                 # 300
EVAL_EVERY = CFG["eval_every"]              # evaluación cada 20 episodios...
EVAL_ORDERS = CFG["n_eval_curve"]           # ...sobre 20 órdenes fijas
EVAL_SEED = 4242                            # las mismas órdenes que la curva del ej. 2
UPDATE_TARGET_AFTER = 10 * CFG["learn_after"]  # como en ej2.train_with_eval

# Fracción del entrenamiento en la que el plan fijo baja epsilon de 1 al mínimo.
# "fijo" es el plan del ejercicio 2. Los otros dos están mal calibrados a
# propósito, para comprobar si el resultado depende de acertar ese calendario.
FIXED_PLANS = {"fijo": CFG["explore_frac"], "fijo rápido": .1, "fijo lento": 1.}
MISCALIBRATED = ("fijo rápido", "fijo lento")


class NeverBuy(TWAP):
    """Política que nunca compra: el peor resultado posible, igual en todas las semillas."""

    def act(self, s):
        return 0


def load_data():
    """Partición de entrenamiento de Repsol, la misma del ejercicio 2."""
    return pd.read_pickle(CFG["data_path"])["train"]


def score_policy(data, env, agent):
    """Mide una política sin exploración en las órdenes fijas de evaluación.

    Devuelve la puntuación (MAE frente a la diagonal más 0,25 por cada punto
    porcentual de volumen pendiente), el MAE y el porcentaje de órdenes
    completadas. Cuanto más baja la puntuación, mejor.
    """
    agent.env = env
    rows = ej2.greedy_eval(agent, env, EVAL_ORDERS, seed=EVAL_SEED)
    mae = rows["mean_abs_dev_pp"]
    pending = 100 * (1 - rows["exec_vol"] / rows["vol_care"])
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
    """Entrena una semilla con un plan fijo (`FIXED_PLANS`) o con el epsilon adaptativo."""
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.config.experimental.enable_op_determinism()
    set_seeds(seed)
    episodes = episodes or EPISODES
    env = ej2.make_env(data, CFG)
    agent = ej2.make_agent(env, CFG)
    fill_buffer(agent, env, CFG["warmup_steps"])

    # Referencias de la regla: el benchmark y la peor política posible.
    target = score_policy(data, env, TWAP(env))[0]
    start = score_policy(data, env, NeverBuy(env))[0]
    score, mae, complete = score_policy(data, env, agent)  # red sin entrenar
    rows = [{
        "episode": 0, "epsilon": np.nan, "score": score, "mae": mae,
        "complete_pct": complete, "progress": progress(score, start, target),
    }]
    # Plan fijo: de 1 a min_epsilon en la fracción del entrenamiento indicada.
    if mode != "adaptativo":
        fixed_decay = (1 - CFG["min_epsilon"]) / (EPISODES * FIXED_PLANS[mode])
    agent.epsilon = 1.

    for offset in range(0, episodes, EVAL_EVERY):
        block = min(EVAL_EVERY, episodes - offset)
        # Adaptativo: epsilon constante dentro del bloque (decay = 0).
        decay = 0. if mode == "adaptativo" else fixed_decay
        history = train(
            agent, env, block, decay, CFG["min_epsilon"],
            CFG["learn_after"], UPDATE_TARGET_AFTER, verbose=False,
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
            agent.epsilon = epsilon_from_progress(p, CFG["min_epsilon"])
        print(
            f"{mode} semilla {seed}, ep {offset + block}: MAE {mae:.2f} pp, "
            f"completas {complete:.0f} %, progreso {p:.2f}", flush=True,
        )

    return pd.DataFrame(rows).assign(
        mode=mode, seed=seed, twap_score=target, start_score=start,
    )


def run_experiment(data, modes=MODES, filename="evaluations.csv", results_dir=RESULTS_DIR, workers=1):
    """Entrena las reglas indicadas con las mismas semillas y guarda las evaluaciones."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    trials = [(mode, seed) for seed in SEEDS for mode in modes]
    modes, seeds = zip(*trials)
    if workers == 1:
        runs = [run_trial(mode, seed, data) for mode, seed in trials]
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            runs = list(pool.map(run_trial, modes, seeds, repeat(data)))
    evaluations = pd.concat(runs, ignore_index=True)
    evaluations.to_csv(results_dir / filename, index=False)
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
    parser.add_argument(
        "--exp", choices=("principal", "calibracion"), default="principal",
        help="principal: plan fijo del ej. 2 frente al adaptativo; "
             "calibracion: planes fijos mal calibrados",
    )
    args = parser.parse_args()
    if args.exp == "principal":
        evaluations = run_experiment(load_data(), workers=args.workers)
    else:
        evaluations = run_experiment(
            load_data(), MISCALIBRATED, "evaluations_calibracion.csv", workers=args.workers,
        )
    print(summarize(evaluations).to_string(index=False))

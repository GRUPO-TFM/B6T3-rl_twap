"""Ejercicio 3: epsilon guiado por la evaluación de la política.

Parte del ejercicio 2 sin tocarlo: mismo entorno, mismo Double DQN, misma
configuración elegida (γ = 0,90 y buffer de 24.000) y mismo panel de 12
órdenes de calibración. Solo cambia de dónde sale epsilon.

    Plan fijo (ejercicio 2):  epsilon baja una cantidad fija por episodio.
    Adaptativo (ejercicio 3): cada `EVAL_EVERY` episodios se pausa la
        exploración, se mide la política en el panel y epsilon se recalcula
        a partir de esa medida. El número de episodio no interviene.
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
from src.training.ej1 import fill_buffer, set_seeds, train
from src.training.ej2 import BASE, ROOT, _make_agent, _make_env, _panel, _rollout, load_data


RESULTS_DIR = ROOT / "ejercicios" / "resultados" / "ej3"
# Configuración elegida en el ejercicio 2 (ejercicios/resultados/ej2/selection.json).
CFG = {**BASE, "gamma": .90, "buffer_size": 24_000}
SEEDS = (42, 84, 126, 168, 210)
MODES = ("fijo", "adaptativo")
EVAL_EVERY = 4      # episodios de entrenamiento entre dos evaluaciones
PANEL_SEED = 801    # mismo panel de calibración que el ejercicio 2


def score_policy(data, scenarios, agent):
    """Mide una política sin exploración en el panel.

    Devuelve la puntuación del ejercicio 2 (MAE frente a la diagonal más 0,25
    por cada punto porcentual de volumen pendiente), el MAE y el porcentaje
    de órdenes completadas. Cuanto más baja la puntuación, mejor.
    """
    metrics = pd.DataFrame(_rollout(data, case, agent)[0] for case in scenarios)
    mae = float(metrics["tracking_mae_pct"].mean())
    fill = float(metrics["final_fill_pct"].mean())
    complete = float(100 * (metrics["final_fill_pct"] == 100).mean())
    return mae + .25 * (100 - fill), mae, complete


def progress(score, start, target):
    """Fracción del camino recorrido entre la red sin entrenar y el TWAP.

    0 = la política puntúa igual (o peor) que antes de entrenar.
    1 = puntúa igual (o mejor) que el TWAP determinista.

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


def run_trial(mode, seed, data, cfg=CFG):
    """Entrena una semilla con el plan fijo o con el epsilon adaptativo."""
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.config.experimental.enable_op_determinism()
    set_seeds(seed)
    scenarios = _panel(data, PANEL_SEED, 12)
    env = _make_env(data)
    agent = _make_agent(env, cfg)
    fill_buffer(agent, env, cfg["buffer_size"])

    # Referencias de la regla: el benchmark y la red antes de entrenar.
    target = score_policy(data, scenarios, TWAP(env))[0]
    start, mae, complete = score_policy(data, scenarios, agent)
    rows = [{
        "episode": 0, "epsilon": np.nan, "score": start, "mae": mae,
        "complete_pct": complete, "progress": 0.,
    }]
    fixed_decay = (1 - cfg["min_epsilon"]) / (cfg["episodes"] * .65)
    agent.epsilon = 1.

    for offset in range(0, cfg["episodes"], EVAL_EVERY):
        agent.env = env  # la evaluación deja al agente apuntando a otro entorno
        block = min(EVAL_EVERY, cfg["episodes"] - offset)
        # Adaptativo: epsilon constante dentro del bloque (decay = 0).
        decay = fixed_decay if mode == "fijo" else 0.
        history = train(
            agent, env, block, decay, cfg["min_epsilon"],
            cfg["learn_after"], cfg["update_target_after"], verbose=False,
        )
        score, mae, complete = score_policy(data, scenarios, agent)
        p = progress(score, start, target)
        rows.append({
            "episode": offset + block, "epsilon": float(history["epsilon"].mean()),
            "score": score, "mae": mae, "complete_pct": complete, "progress": p,
        })
        if mode == "adaptativo":
            # Se usa la última medida, no la mejor: si la política empeora,
            # el progreso cae y la exploración vuelve a subir.
            agent.epsilon = epsilon_from_progress(p, cfg["min_epsilon"])
        print(
            f"{mode} semilla {seed}, ep {offset + block}: MAE {mae:.2f} pp, "
            f"completas {complete:.0f} %, progreso {p:.2f}", flush=True,
        )

    return pd.DataFrame(rows).assign(mode=mode, seed=seed, twap_score=target)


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

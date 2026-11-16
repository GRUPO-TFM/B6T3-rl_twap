"""Entrenamiento y experimentos del Ejercicio 2 (replicar un TWAP).

Reutiliza los bucles del Ejercicio 1 (`fill_buffer`, `train`, `evaluate`), que son los
del taller. Solo añade una evaluación periódica sin exploración (ε = 0) para ver cuándo
aprende de verdad la política, y los experimentos de la segunda parte.

Uso (experimentos de la segunda parte, en paralelo):
    python -m src.training.ej2 --exp gamma  [--workers 12]
    python -m src.training.ej2 --exp buffer
    python -m src.training.ej2 --exp tail
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

from src.training.ej1 import evaluate, fill_buffer, set_seeds, train

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "ejercicios" / "resultados"

# Configuración base. Cada valor está justificado en el notebook (sección 5).
BASE = {
    "data_path": str(ROOT / "data" / "new_version" / "rep_data.pkl"),
    "block_threshold": 50_500,    # como en el Ejercicio 1; solo afecta al slippage del informe
    "gamma": 0.5,                 # recompensa inmediata y densa; elegido con el experimento de γ
    "tail_reward": True,          # cobrar el resto del horizonte al completar antes de tiempo
    "alpha": 1e-3,                # el mejor del Ejercicio 1
    "hidden_neurons": 64,         # como en el Ejercicio 1 (estabilidad, no capacidad)
    "batch_size": 32,
    "learn_after": 8,             # 1 actualización de la red cada 8 steps
    "buffer_size": 50_000,        # ≈ 100 partidas de ~500 steps (regla del profesor)
    "warmup_steps": 12_500,       # ≈ 25 partidas aleatorias antes de entrenar
    "nepisodes": 300,             # converge hacia el episodio 150; margen para las semillas lentas
    "explore_frac": 0.5,          # ε baja de 1 a min_epsilon en la primera mitad
    "min_epsilon": 0.05,
    "eval_every": 20,             # evaluación sin exploración cada 20 episodios…
    "n_eval_curve": 20,           # …sobre 20 episodios fijos
    "n_eval": 150,                # evaluación final
}


def make_env(data, cfg):
    from src.envs.twap_env import TwapEnv
    return TwapEnv(
        data, gamma=cfg["gamma"],
        tail_reward=cfg.get("tail_reward", True),
        look_back=60, block_threshold=cfg.get("block_threshold"), explore_mode="adaptive",
    )


def make_agent(env, cfg):
    from src.agents.twap_agents import TwapDDQNAgent
    return TwapDDQNAgent(
        env, gamma=cfg["gamma"], epsilon=1.0, alpha=cfg["alpha"],
        batch_size=cfg["batch_size"], buffer_size=cfg["buffer_size"],
        hidden_neurons=cfg["hidden_neurons"],
    )


def greedy_eval(agent, env, n: int, seed: int) -> pd.DataFrame:
    """`evaluate` del Ejercicio 1 (ε = 0, episodios fijos) sin alterar el azar del entrenamiento.

    `evaluate` fija semillas antes de cada episodio. Sin guardar y restaurar el estado
    del generador, después de cada evaluación el entrenamiento repetiría los mismos episodios.
    """
    state = np.random.get_state()
    try:
        return evaluate(agent, env, n_episodes=n, seed=seed)
    finally:
        np.random.set_state(state)


def train_with_eval(agent, env, cfg, verbose=False):
    """Bucle de entrenamiento del taller por tramos de `eval_every` episodios.

    Entre tramos se evalúa la política sin exploración. La curva de recompensa del
    entrenamiento mezcla aprendizaje y exploración; esta curva solo mide lo aprendido
    (consejos §11: "evaluar sin exploración").
    """
    decay = (1.0 - cfg["min_epsilon"]) / (cfg["explore_frac"] * cfg["nepisodes"])
    hists, curve = [], []
    done_eps = 0
    while done_eps < cfg["nepisodes"]:
        n = min(cfg["eval_every"], cfg["nepisodes"] - done_eps)
        h = train(agent, env, n, decay, cfg["min_epsilon"], learn_after=cfg["learn_after"],
                  update_target_after=10 * cfg["learn_after"], verbose=False)
        h["episode"] += done_eps
        hists.append(h)
        done_eps += n
        ev = greedy_eval(agent, env, cfg["n_eval_curve"], seed=4242)
        curve.append({
            "episode": done_eps, "epsilon": agent.epsilon,
            "mean_abs_dev_pp": ev["mean_abs_dev_pp"].mean(), "max_abs_dev_pp": ev["max_abs_dev_pp"].max(),
            "mean_abs_dev": ev["mean_abs_dev"].mean(), "max_abs_dev": ev["max_abs_dev"].max(),
            "completed_pct": 100 * ev["completed"].mean(), "spacing_cv": ev["spacing_cv"].mean(),
            "return": ev["return"].mean(),
        })
        if verbose:
            c = curve[-1]
            print(f"episodio {done_eps:4d} | ε {c['epsilon']:.2f} | |d| medio {c['mean_abs_dev']:.2f} "
                  f"| |e| medio {c['mean_abs_dev_pp']:.2f} pp | completas {c['completed_pct']:.0f}%", flush=True)
    return pd.concat(hists, ignore_index=True), pd.DataFrame(curve)


def run_config(cfg: dict) -> dict:
    """Entrena una configuración y la evalúa sin exploración (se usa en los experimentos)."""
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    data = pd.read_pickle(cfg["data_path"])
    set_seeds(cfg["seed"])
    env = make_env(data["train"], cfg)
    agent = make_agent(env, cfg)
    t0 = time.time()
    fill_buffer(agent, env, cfg["warmup_steps"])
    hist, curve = train_with_eval(agent, env, cfg)
    # El enunciado pide resultados en train. Los episodios de evaluación son distintos de
    # los de entrenamiento (otra semilla) y el problema no depende del mercado (ver notebook).
    ev = greedy_eval(agent, env, cfg["n_eval"], seed=777)
    keys = {k: (str(v) if isinstance(v, tuple) else v) for k, v in cfg.items() if k != "data_path"}
    summary = {
        **keys,
        "mean_abs_dev_pp": ev["mean_abs_dev_pp"].mean(),
        "max_abs_dev_pp": ev["max_abs_dev_pp"].max(),
        "mean_abs_dev": ev["mean_abs_dev"].mean(),
        "max_abs_dev": ev["max_abs_dev"].max(),
        "completed_pct": 100 * ev["completed"].mean(),
        "pct_time_used": ev["pct_time_used"].mean(),
        "spacing_cv": ev["spacing_cv"].mean(),
        "return": ev["return"].mean(),
        "minutes": (time.time() - t0) / 60,
    }
    tag = {k: keys[k] for k in ("gamma", "buffer_size", "tail_reward", "seed")}
    return {"summary": summary, "history": hist.assign(**tag), "curve": curve.assign(**tag)}


# ---------------------------------------------------------------- experimentos (2ª parte)
SEEDS = [0, 1, 2]
EXPERIMENTS = {
    # γ: hipótesis "con recompensa inmediata, γ bajo basta; γ muy alto desestabiliza"
    "gamma": [{"gamma": g} for g in (0.0, 0.5, 0.9, 0.95, 0.99, 0.999)],
    # Buffer, en partidas de ~500 steps: 10, 100 y 300 partidas
    "buffer": [{"buffer_size": b} for b in (5_000, 50_000, 150_000)],
    # Recompensa de cola: ¿se "escapa" el agente terminando antes si no se cobra el resto?
    # Con γ = 0,5 (el elegido) y con γ = 0,9, porque el incentivo a escapar crece con γ.
    "tail": [{"tail_reward": t, "gamma": g} for g in (0.5, 0.9) for t in (True, False)],
}


def run_experiment(name: str, workers: int):
    cfgs = [{**BASE, **over, "seed": s} for over in EXPERIMENTS[name] for s in SEEDS]
    with ProcessPoolExecutor(max_workers=min(workers, len(cfgs))) as ex:
        res = list(ex.map(run_config, cfgs))
    RESULTS.mkdir(parents=True, exist_ok=True)
    summ = pd.DataFrame([r["summary"] for r in res])
    summ.to_csv(RESULTS / f"ej2_{name}.csv", index=False)
    pd.concat([r["curve"] for r in res]).to_csv(RESULTS / f"ej2_{name}_curves.csv", index=False)
    cols = ["gamma", "buffer_size", "tail_reward", "seed", "mean_abs_dev_pp", "max_abs_dev_pp", "mean_abs_dev",
            "completed_pct", "pct_time_used", "spacing_cv", "minutes"]
    print(summ[cols].round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPERIMENTS), required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = ap.parse_args()
    run_experiment(a.exp, a.workers)

"""Entrenamiento y experimentos del Ejercicio 4 (idea A: un TWAP que elige el momento de cada compra).

Reutiliza los bucles de los ejercicios 1 y 2 (`fill_buffer`, `train`, `greedy_eval`) y la red, la
memoria y la exploración del Ejercicio 2 (`ej2.BASE`). Solo añade:
- el entorno `TwapMarketEnv` (estado con el libro y recompensa con el precio);
- la elección del mejor checkpoint en VALIDACIÓN (idea del Ejercicio 3 y la idea C del enunciado);
- la evaluación final en TEST, que no se usa para ninguna decisión.

Uso (experimentos, en paralelo):
    python -m src.training.ej4 --exp lambda   [--workers 12]
    python -m src.training.ej4 --exp pending
    python -m src.training.ej4 --exp gamma
    python -m src.training.ej4 --exp final      # entrena y guarda los pesos del agente final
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

from src.training.ej1 import fill_buffer, set_seeds, train
from src.training.ej2 import BASE as BASE_EJ2, greedy_eval, make_agent

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "ejercicios" / "resultados" / "ej4"

# Configuración base. Todo lo que no se menciona es el Ejercicio 2 tal cual (red 2×64, α, lote,
# buffer de 50.000, llenado inicial, 300 episodios, ε lineal y la recompensa de cola).
BASE = {
    **BASE_EJ2,
    "gamma": 0.9,          # esperar a un precio mejor rinde unos steps después (sección 4 del notebook)
    "price_weight": 3.0,   # λ: elegido con el experimento "lambda" en validación
    "price_window": 10,    # H: ask medio de referencia de los próximos 10 steps (≈ 1/ρ)
    "pending_weight": 10.0,  # P: multa por pp sin comprar al final (experimento "pending")
    "n_ckpt": 20,          # episodios de validación para elegir el checkpoint (cada eval_every)
    "n_eval": 150,         # evaluación final (validación y test)
    "extra_features": (),  # variables opcionales del estado (experimento "features", sección 10)
}
SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = "train", "val", "test"
SEED_CKPT, SEED_EVAL = 4242, 777


def make_env(data, cfg):
    from src.envs.twap_market_env import TwapMarketEnv
    return TwapMarketEnv(
        data, price_weight=cfg["price_weight"], price_window=cfg["price_window"],
        pending_weight=cfg["pending_weight"], extra_features=cfg["extra_features"],
        gamma=cfg["gamma"], tail_reward=True,
        look_back=60, block_threshold=cfg["block_threshold"], explore_mode="adaptive",
    )


def summarize(ev: pd.DataFrame) -> dict:
    """Las métricas que se comparan: seguimiento del plan (ej. 2) y precio (ej. 1)."""
    return {
        "mean_abs_dev_pp": ev["mean_abs_dev_pp"].mean(),
        "max_abs_dev_pp": ev["max_abs_dev_pp"].max(),
        "completed_pct": 100 * ev["completed"].mean(),
        "pct_time_used": 100 * ev["pct_time_used"].mean(),
        "slippage_bps": ev["slippage_bps"].mean(),
        "slippage_std": ev["slippage_bps"].std(),
        "price_cost_bps": ev["price_cost_bps"].mean(),
        "return": ev["return"].mean(),
    }


def train_with_checkpoint(agent, env, env_val, cfg, verbose=False):
    """Bucle del taller por tramos de `eval_every` episodios, guardando el mejor checkpoint.

    EJ4: tras cada tramo se evalúa la política sin exploración en `n_ckpt` episodios fijos de
    VALIDACIÓN y se guarda la copia de la red si su retorno medio (el propio objetivo del agente:
    plan + precio + multa) es el mejor hasta ahora. Al final se recuperan esos pesos.
    - Por qué: en las pruebas, con el término de precio la política del último episodio varía mucho
      entre semillas (a veces deja órdenes sin completar). Es lo que vio el Ejercicio 3: el mejor
      checkpoint estabiliza el resultado. También es la idea C del enunciado (guardar y recuperar).
    - Por qué en validación: la política aprende patrones del mercado y podría sobreajustarse a los
      días de train. El test queda reservado para el resultado final.
    """
    decay = (1.0 - cfg["min_epsilon"]) / (cfg["explore_frac"] * cfg["nepisodes"])
    hists, curve = [], []
    best, best_w, done_eps = -np.inf, None, 0
    while done_eps < cfg["nepisodes"]:
        n = min(cfg["eval_every"], cfg["nepisodes"] - done_eps)
        h = train(agent, env, n, decay, cfg["min_epsilon"], learn_after=cfg["learn_after"],
                  update_target_after=10 * cfg["learn_after"], verbose=False)
        h["episode"] += done_eps
        hists.append(h)
        done_eps += n
        s = summarize(greedy_eval(agent, env_val, cfg["n_ckpt"], seed=SEED_CKPT))
        is_best = s["return"] > best
        if is_best:
            best, best_w = s["return"], [w.copy() for w in agent.primary_model.get_weights()]
        curve.append({"episode": done_eps, "epsilon": agent.epsilon, "best": is_best, **s})
        if verbose:
            print(f"episodio {done_eps:4d} | ε {agent.epsilon:.2f} | retorno val {s['return']:8.1f} | "
                  f"|e| {s['mean_abs_dev_pp']:.2f} pp | slippage {s['slippage_bps']:.2f} pb | "
                  f"completas {s['completed_pct']:.0f}%{'  ← mejor' if is_best else ''}", flush=True)
    agent.primary_model.set_weights(best_w)
    agent._refresh(agent.primary_model)
    return pd.concat(hists, ignore_index=True), pd.DataFrame(curve)


def run_config(cfg: dict, save_weights: Path = None) -> dict:
    """Entrena una configuración (mejor checkpoint en validación) y la evalúa en validación y test."""
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    data = pd.read_pickle(cfg["data_path"])
    set_seeds(cfg["seed"])
    env = make_env(data[SPLIT_TRAIN], cfg)
    env_val, env_test = make_env(data[SPLIT_VAL], cfg), make_env(data[SPLIT_TEST], cfg)
    agent = make_agent(env, cfg)
    t0 = time.time()
    fill_buffer(agent, env, cfg["warmup_steps"])
    hist, curve = train_with_checkpoint(agent, env, env_val, cfg)
    if save_weights is not None:
        agent.primary_model.save_weights(save_weights)
    tag = {k: cfg[k] for k in ("price_weight", "pending_weight", "gamma", "seed")}
    tag["features"] = "+".join(("libro", *cfg["extra_features"]))
    rows = []
    for split, e in (("val", env_val), ("test", env_test)):
        rows.append({**tag, "split": split, **summarize(greedy_eval(agent, e, cfg["n_eval"], seed=SEED_EVAL))})
    return {"summary": rows, "history": hist.assign(**tag), "curve": curve.assign(**tag),
            "minutes": (time.time() - t0) / 60}


# ---------------------------------------------------------------- experimentos
SEEDS = [0, 1, 2]
EXPERIMENTS = {
    # λ: de "solo el plan" (0, el Ejercicio 2 con el libro en el estado) a muy oportunista
    "lambda": [{"price_weight": lam} for lam in (0.0, 1.0, 3.0, 10.0, 30.0)],
    # Multa por pendientes: ¿hace falta con el λ elegido?
    "pending": [{"pending_weight": p} for p in (0.0, 10.0)],
    # γ: 0,5 (el del Ejercicio 2) frente a 0,9, con el λ elegido
    "gamma": [{"gamma": g} for g in (0.5, 0.9)],
    # Variables adicionales del estado (sección 10): volatilidad, flujo de órdenes y las dos
    "features": [{"extra_features": f} for f in ((), ("vol",), ("ofi",), ("vol", "ofi"))],
}


def run_experiment(name: str, workers: int):
    cfgs = [{**BASE, **over, "seed": s} for over in EXPERIMENTS[name] for s in SEEDS]
    with ProcessPoolExecutor(max_workers=min(workers, len(cfgs))) as ex:
        res = list(ex.map(run_config, cfgs))
    RESULTS.mkdir(parents=True, exist_ok=True)
    summ = pd.DataFrame([row for r in res for row in r["summary"]])
    summ.to_csv(RESULTS / f"{name}.csv", index=False)
    pd.concat([r["curve"] for r in res]).to_csv(RESULTS / f"{name}_curves.csv", index=False)
    print(summ.round(3).to_string())


def run_final():
    """Agente final: configuración BASE, semilla 0. Guarda pesos, historial y curva."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    r = run_config({**BASE, "seed": 0}, save_weights=RESULTS / "ddqn.weights.h5")
    r["history"].to_csv(RESULTS / "final_history.csv", index=False)
    r["curve"].to_csv(RESULTS / "final_curve.csv", index=False)
    print(pd.DataFrame(r["summary"]).round(3).to_string(), f"\n{r['minutes']:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=[*EXPERIMENTS, "final"], required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = ap.parse_args()
    run_final() if a.exp == "final" else run_experiment(a.exp, a.workers)

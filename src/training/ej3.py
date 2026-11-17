"""Ejercicio 3: epsilon guiado por la evaluación de la política.

Parte del ejercicio 2 sin tocarlo: mismo entorno (`TwapEnv`), mismo Double DQN,
misma recompensa y misma configuración (`ej2.BASE`). Solo cambia de dónde sale
epsilon, y se añade la vuelta al mejor checkpoint.

    Plan fijo (ejercicio 2):  epsilon baja una cantidad fija por episodio.
    Adaptativo (ejercicio 3): cada `EVAL_EVERY` episodios se pausa la
        exploración, se mide la política en un conjunto fijo de órdenes y
        epsilon se recalcula a partir de esa medida. Si la política empeora
        claramente, se vuelve al mejor checkpoint.

El fichero está ordenado como el notebook:
    1. Entorno y agente      4. Checkpoints
    2. Medir la política     5. Entrenamiento
    3. De la mejora a ε      6. Experimentos y resumen
"""

from concurrent.futures import ProcessPoolExecutor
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
from src.agents.twap_agents import RoundTWAP
from src.training import ej2
from src.training.ej1 import fill_buffer, set_seeds, train


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "ejercicios" / "resultados" / "ej3"

# Todo sale del ejercicio 2, para que la única diferencia sea epsilon.
CFG = ej2.BASE                                 # γ = 0,5, buffer de 50.000, ...
EPISODES = CFG["nepisodes"]                    # 300
MIN_EPSILON = CFG["min_epsilon"]               # 0,05
EVAL_EVERY = CFG["eval_every"]                 # evaluación cada 20 episodios...
EVAL_ORDERS = CFG["n_eval_curve"]              # ...sobre 20 órdenes fijas...
EVAL_SEED = 4242                               # ...las mismas que la curva del ej. 2
FINAL_ORDERS = CFG["n_eval"]                   # evaluación final: 150 órdenes...
FINAL_SEED = 777                               # ...las mismas que el resultado del ej. 2
UPDATE_TARGET_AFTER = 10 * CFG["learn_after"]  # como en ej2.train_with_eval

# Semillas 0 a 4: la 0 es la del agente final del ejercicio 2.
SEEDS = (0, 1, 2, 3, 4)

# Vuelta al mejor checkpoint: si el error duplica el del mejor checkpoint
# durante dos evaluaciones seguidas.
ROLLBACK_FACTOR = 2.
ROLLBACK_PATIENCE = 2

# Fracción del entrenamiento en la que el plan fijo baja epsilon de 1 al mínimo.
# "fijo" es el plan del ejercicio 2; los otros dos están mal calibrados a propósito.
FIXED_PLANS = {"fijo rápido": .1, "fijo": CFG["explore_frac"], "fijo lento": 1.}

# Experimento: (reglas de epsilon, tipo de exploración)
EXPERIMENTS = {
    "principal": (("fijo", "adaptativo"), "dirigida"),
    "calibracion": (("fijo rápido", "fijo lento"), "dirigida"),
    "moneda": (("fijo rápido", "fijo", "fijo lento", "adaptativo"), "moneda"),
}


# ---------------------------------------------------------------- 1. Entorno y agente
def make_env(data, exploration="dirigida"):
    """Entorno del ejercicio 2, con su exploración o con una moneda al 50 %.

    - "dirigida": la del ejercicio 2. La acción aleatoria compra con
      probabilidad títulos pendientes / pasos restantes, es decir, ya es un
      TWAP con ruido.
    - "moneda": la acción aleatoria compra con probabilidad 0,5, sin mirar el
      plan. Solo se usa para comprobar si el calendario de epsilon importa
      cuando la exploración no está dirigida.
    """
    env = ej2.make_env(data, CFG)
    if exploration == "moneda":
        env.action_sample = lambda: int(np.random.random() < .5)
    return env


def make_agent(env):
    """Double DQN del ejercicio 2, con su configuración."""
    return ej2.make_agent(env, CFG)


def load_data():
    """Partición de entrenamiento de Repsol, la misma del ejercicio 2."""
    return pd.read_pickle(CFG["data_path"])["train"]


# ---------------------------------------------------------------- 2. Medir la política
def score_policy(agent, env, n_orders=EVAL_ORDERS, seed=EVAL_SEED):
    """Ejecuta la política sin exploración sobre órdenes fijas.

    Devuelve el MAE medio frente a la diagonal (pp de la orden), que es la
    puntuación (más bajo es mejor), y el % de órdenes completadas. El MAE se
    mide sobre todo el horizonte, así que el volumen que quede pendiente al
    final ya cuenta como desviación.
    """
    agent.env = env
    rows = ej2.greedy_eval(agent, env, n_orders, seed=seed)
    return float(rows["mean_abs_dev_pp"].mean()), float(100 * rows["completed"].mean())


class NeverBuy(TWAP):
    """No compra nunca: la peor política posible, igual en todas las semillas."""

    def act(self, s):
        return 0


def references(env):
    """Las tres referencias, medidas en las mismas órdenes que el agente.

    - inicio:   no comprar nunca (0 % de progreso).
    - objetivo: el TWAP de redondeo, la mejor política posible con esta
                recompensa (100 % de progreso).
    - TWAP:     el TWAP determinista del enunciado, el benchmark de las figuras.
    """
    start = score_policy(NeverBuy(env), env)[0]
    target = score_policy(RoundTWAP(env), env)[0]
    twap = score_policy(TWAP(env), env)[0]
    return start, target, twap


# ---------------------------------------------------------------- 3. De la mejora a ε
def progress(score, start, target):
    """Fracción del camino recorrido entre no comprar nunca y el óptimo.

    En escala logarítmica: dividir el error entre dos aporta siempre el mismo
    progreso. Acotado entre 0 y 1.
    """
    return float(np.clip(np.log(start / score) / np.log(start / target), 0., 1.))


def epsilon_from_progress(p):
    """Epsilon baja en proporción al progreso y nunca llega a cero."""
    return MIN_EPSILON + (1. - MIN_EPSILON) * (1. - p)


# ---------------------------------------------------------------- 4. Checkpoints
class Checkpoint:
    """Copia en memoria de las dos redes del agente y de su puntuación."""

    def __init__(self, agent, score, episode):
        self.weights = [model.get_weights() for model in (agent.primary_model, agent.target_model)]
        self.score = score
        self.episode = episode

    def restore(self, agent):
        for model, weights in zip((agent.primary_model, agent.target_model), self.weights):
            model.set_weights(weights)
            agent._refresh(model)  # copia en numpy que usa el agente para actuar


def is_clearly_worse(score, best):
    """El error duplica, o más, el del mejor checkpoint."""
    return score > ROLLBACK_FACTOR * best.score


# ---------------------------------------------------------------- 5. Entrenamiento
def fixed_decay(mode):
    """Cuánto baja epsilon por episodio con un plan fijo."""
    return (1. - MIN_EPSILON) / (EPISODES * FIXED_PLANS[mode])


def run_trial(mode, seed, data, exploration="dirigida", episodes=None):
    """Entrena una semilla con un plan fijo o con la regla adaptativa.

    Devuelve la curva de evaluaciones (cada `EVAL_EVERY` episodios) y la
    evaluación final en 150 órdenes, con los últimos pesos y con el mejor
    checkpoint. La vuelta atrás solo se aplica con la regla adaptativa; con
    los planes fijos el checkpoint solo se guarda para la evaluación final.
    """
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.config.experimental.enable_op_determinism()
    set_seeds(seed)
    episodes = episodes or EPISODES
    adaptive = mode == "adaptativo"

    env = make_env(data, exploration)
    agent = make_agent(env)
    fill_buffer(agent, env, CFG["warmup_steps"])
    start, target, twap = references(env)

    score, complete = score_policy(agent, env)  # red sin entrenar
    rows = [{"episode": 0, "epsilon": np.nan, "score": score, "complete_pct": complete,
             "progress": progress(score, start, target), "rollback": False}]
    agent.epsilon = 1.
    decay = 0. if adaptive else fixed_decay(mode)
    best, bad_streak = None, 0

    for offset in range(0, episodes, EVAL_EVERY):
        # a) Entrenar un bloque. Con la regla adaptativa, epsilon es constante dentro del bloque.
        block = min(EVAL_EVERY, episodes - offset)
        history = train(agent, env, block, decay, MIN_EPSILON,
                        CFG["learn_after"], UPDATE_TARGET_AFTER, verbose=False)
        episode = offset + block

        # b) Medir la política sin exploración.
        score, complete = score_policy(agent, env)

        # c) Guardar el mejor checkpoint y contar evaluaciones claramente peores.
        if best is None or score < best.score:
            best, bad_streak = Checkpoint(agent, score, episode), 0
        elif is_clearly_worse(score, best):
            bad_streak += 1
        else:
            bad_streak = 0

        # d) Regla adaptativa: volver atrás si hace falta y recalcular epsilon.
        rollback = adaptive and bad_streak >= ROLLBACK_PATIENCE
        if rollback:
            best.restore(agent)
            bad_streak = 0
        p = progress(best.score if rollback else score, start, target)
        if adaptive:
            agent.epsilon = epsilon_from_progress(p)

        rows.append({"episode": episode, "epsilon": float(history["epsilon"].mean()),
                     "score": score, "complete_pct": complete, "progress": p, "rollback": rollback})
        print(f"{exploration} · {mode} · semilla {seed} · ep {episode}: MAE {score:.2f} pp, "
              f"completas {complete:.0f} %, progreso {p:.2f}{' · vuelta atrás' if rollback else ''}",
              flush=True)

    # e) Evaluación final en las 150 órdenes del ejercicio 2.
    last_mae, last_complete = score_policy(agent, env, FINAL_ORDERS, FINAL_SEED)
    best.restore(agent)
    best_mae, best_complete = score_policy(agent, env, FINAL_ORDERS, FINAL_SEED)

    tags = {"mode": mode, "seed": seed, "exploration": exploration}
    curve = pd.DataFrame(rows).assign(**tags, start_score=start, target_score=target, twap_score=twap)
    final = {**tags, "best_episode": best.episode, "rollbacks": int(curve["rollback"].sum()),
             "last_mae": last_mae, "last_complete_pct": last_complete,
             "best_mae": best_mae, "best_complete_pct": best_complete}
    return curve, final


# ---------------------------------------------------------------- 6. Experimentos y resumen
def _run(job):
    mode, seed, exploration, data = job
    return run_trial(mode, seed, data, exploration)


def run_experiment(name, data, results_dir=RESULTS_DIR, workers=1):
    """Entrena todas las reglas de un experimento con las mismas semillas y guarda los CSV."""
    modes, exploration = EXPERIMENTS[name]
    jobs = [(mode, seed, exploration, data) for seed in SEEDS for mode in modes]
    if workers == 1:
        results = [_run(job) for job in jobs]
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(_run, jobs))
    curves = pd.concat([curve for curve, _ in results], ignore_index=True)
    finals = pd.DataFrame([final for _, final in results])
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    curves.to_csv(results_dir / f"{name}_curves.csv", index=False)
    finals.to_csv(results_dir / f"{name}_final.csv", index=False)
    return curves, finals


def load_results(name, results_dir=RESULTS_DIR):
    """Lee los CSV publicados de un experimento."""
    results_dir = Path(results_dir)
    return (pd.read_csv(results_dir / f"{name}_curves.csv"),
            pd.read_csv(results_dir / f"{name}_final.csv"))


def summarize(curves, finals):
    """Una fila por regla: medias de las cinco semillas."""
    rows = []
    for (mode, seed), run in curves.groupby(["mode", "seed"], sort=False):
        trained = run[run["episode"] > 0]
        reached = trained.loc[trained["score"] <= trained["twap_score"], "episode"]
        rows.append({"regla": mode, "semilla": seed,
                     "primer episodio al nivel del TWAP": reached.iloc[0] if len(reached) else np.nan,
                     "epsilon medio": trained["epsilon"].mean()})
    per_seed = pd.DataFrame(rows).merge(
        finals.rename(columns={"mode": "regla", "seed": "semilla"}), on=["regla", "semilla"])
    order = [m for m in ("fijo rápido", "fijo", "fijo lento", "adaptativo") if m in set(per_seed["regla"])]
    table = per_seed.groupby("regla").agg(**{
        "primer episodio al nivel del TWAP": ("primer episodio al nivel del TWAP", "mean"),
        "semillas que lo alcanzan": ("primer episodio al nivel del TWAP", "count"),
        "epsilon medio": ("epsilon medio", "mean"),
        "vueltas atrás": ("rollbacks", "sum"),
        "MAE final, últimos pesos (pp)": ("last_mae", "mean"),
        "MAE final, mejor checkpoint (pp)": ("best_mae", "mean"),
        "completas, mejor checkpoint (%)": ("best_complete_pct", "mean"),
    })
    return table.reindex(order)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", choices=(*EXPERIMENTS, "todos"), default="todos")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    names = list(EXPERIMENTS) if args.exp == "todos" else [args.exp]
    data = load_data()
    for name in names:
        curves, finals = run_experiment(name, data, workers=args.workers)
        print(f"\n== {name}\n{summarize(curves, finals).round(3).to_string()}\n", flush=True)

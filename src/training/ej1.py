"""Bucles de interacción del Ejercicio 1: llenado del buffer, entrenamiento,
evaluación y una configuración completa para la búsqueda de hiperparámetros.

El orden de interacción es el del taller:
    s = env.reset() → a = agent.act(s) → s1, r, done = env.step(a)
    → agent.experience(s, a, r, s1, done) → agent.learn() cada `learn_after`
    → agent.update_target() cada `update_target_after` → epsilon decae al final
    de cada episodio.
"""
import os
import random
import time

os.environ["KERAS_BACKEND"] = "tensorflow"  # se fuerza: la variable global del usuario vale "torch"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd


def set_seeds(seed: int):
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)  # python, numpy, TF y el generador de Keras 3


def fill_buffer(agent, env, buffer_size: int, verbose: bool = False) -> int:
    """Llena el buffer con experiencias de la política de exploración (epsilon = 1)."""
    eps_backup = agent.epsilon
    agent.epsilon = 1.0
    s = env.reset()
    for exps in range(buffer_size):
        a = agent.act(s)
        s1, r, done, _ = env.step(a)
        agent.experience(s, a, r, s1, done)
        s = s1
        if verbose and not exps % 10000:
            print(f"buffer exps: {exps}")
        if done:
            s = env.reset()
    agent.epsilon = eps_backup
    return len(agent.buffer)


def train(agent, env, nepisodes: int, epsilon_decay: float, min_epsilon: float,
          learn_after: int, update_target_after: int, n_log: int = 25,
          verbose: bool = True) -> pd.DataFrame:
    """Bucle de entrenamiento del taller, con registro por episodio."""
    agent.set_trainable(True)
    learn_counter = 0
    mse = np.nan
    rows = []
    t0 = time.time()
    for episode in range(nepisodes):
        s = env.reset()
        step, cum_reward, dis_cum_reward = 0, 0.0, 0.0
        while True:
            a = agent.act(s)
            s1, r, done, _ = env.step(a)
            agent.experience(s, a, r, s1, done)
            learn_counter += 1
            cum_reward += r
            dis_cum_reward += agent.gamma ** step * r
            s = s1
            step += 1
            if not learn_counter % learn_after:
                mse = agent.learn()
            if not learn_counter % update_target_after:
                agent.update_target()
            if done:
                eps_used = agent.epsilon
                agent.epsilon = max(agent.epsilon - epsilon_decay, min_epsilon)
                summ = env.episode_summary()
                rows.append({
                    "episode": episode, "reward": cum_reward, "disc_reward": dis_cum_reward,
                    "loss": mse, "steps": step, "epsilon": eps_used,
                    "completed": summ["completed"], "slippage_bps": summ["slippage_bps"],
                    "pct_time_used": summ["pct_time_used"], "first_buy_pct": summ["first_buy_pct"],
                })
                if verbose and not episode % n_log:
                    h = pd.DataFrame(rows[-n_log:])
                    print(
                        f"Episode: {episode:4d} | steps: {h.steps.mean():6.1f} | "
                        f"rew: {h.reward.mean():7.2f} | mse: {mse:8.3f} | "
                        f"eps: {eps_used:.2f} | completas: {100 * h.completed.mean():5.1f}% | "
                        f"{time.time() - t0:5.0f}s"
                    )
                break
    agent.set_trainable(False)
    return pd.DataFrame(rows)


def evaluate(agent, env, n_episodes: int = 200, seed: int = 12345) -> pd.DataFrame:
    """Evalúa una política sobre episodios reproducibles.

    Antes de cada `reset()` se fija la semilla seed + i, así que el episodio i
    (día, hora, duración y tamaño) es el mismo para todos los agentes. Las
    comparaciones son pareadas.
    """
    trainable = getattr(agent, "_trainable", False)
    agent.set_trainable(False)
    rows = []
    for i in range(n_episodes):
        np.random.seed(seed + i)
        s = env.reset()
        np.random.seed(10_000_000 + seed + i)  # azar del agente, separado del episodio
        ret = 0.0
        while True:
            a = agent.act(s)
            s, r, done, _ = env.step(a)
            ret += r
            if done:
                break
        row = env.episode_summary()
        row.update({"episode": i, "return": ret})
        rows.append(row)
    agent.set_trainable(trainable)
    return pd.DataFrame(rows)


def make_env(data, cfg=None):
    from src.envs.best_execution_env import BestExecutionEnv
    cfg = cfg or {}
    return BestExecutionEnv(
        data, look_back=60,
        reward_scale=cfg.get("reward_scale", 1e4),
        pending_penalty_bps=cfg.get("pending_penalty_bps", 50.0),
        block_threshold=cfg.get("block_threshold"),
        explore_mode=cfg.get("explore_mode", "adaptive"),
    )


def run_config(cfg: dict) -> dict:
    """Entrena y evalúa una configuración (se usa en la búsqueda en paralelo)."""
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from src.agents.baselines import FastDDQNAgent

    data = pd.read_pickle(cfg["data_path"])
    set_seeds(cfg["seed"])
    env_tr = make_env(data["train"], cfg)
    env_val = make_env(data["val"], cfg)
    agent = FastDDQNAgent(
        env_tr, gamma=cfg["gamma"], epsilon=1.0, alpha=cfg["alpha"],
        batch_size=cfg["batch_size"], buffer_size=cfg["buffer_size"],
        hidden_neurons=cfg["hidden_neurons"],
    )
    t0 = time.time()
    fill_buffer(agent, env_tr, cfg["buffer_size"])
    decay = (1.0 - cfg["min_epsilon"]) / (cfg["explore_frac"] * cfg["nepisodes"])
    hist = train(agent, env_tr, cfg["nepisodes"], decay, cfg["min_epsilon"],
                 learn_after=cfg["learn_after"], update_target_after=10 * cfg["learn_after"],
                 verbose=False)
    ev = evaluate(agent, env_val, n_episodes=cfg.get("n_eval", 150), seed=777)
    out = {k: v for k, v in cfg.items() if k != "data_path"}
    out.update({
        "val_return": ev["return"].mean(),
        "val_return_std": ev["return"].std(),
        "val_slippage_bps": ev["slippage_bps"].mean(),
        "val_completed_pct": 100 * ev["completed"].mean(),
        "val_pct_time_used": ev["pct_time_used"].mean(),
        "train_return_last100": hist["reward"].tail(100).mean(),
        "final_loss": hist["loss"].tail(50).mean(),
        "minutes": (time.time() - t0) / 60,
    })
    return {"summary": out, "history": hist.assign(**{k: cfg[k] for k in ("gamma", "alpha", "hidden_neurons", "buffer_size", "seed")})}

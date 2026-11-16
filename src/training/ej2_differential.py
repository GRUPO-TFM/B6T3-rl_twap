"""Reproduce la alternativa de recompensa diferencial del ejercicio 2."""

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import json
from pathlib import Path

if __name__ == "__main__":
    import os

    # Evita que cada proceso de la rejilla use todos los hilos de la máquina.
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd

from src.training.ej1 import fill_buffer, set_seeds, train
from src.agents.baselines import FastDDQNAgent
from src.envs.twap_tracking_env import EpisodeScenario, TwapTrackingEnv


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "ejercicios" / "resultados" / "ej2"
BASE = {
    "alpha": .001,
    "hidden_neurons": 64,
    "batch_size": 32,
    "learn_after": 8,
    "update_target_after": 80,
    "min_epsilon": .05,
    "episodes": 72,
}
GRID = (
    ("γ=0, buffer 8k", 0., 8_000),
    ("γ=0,50, buffer 8k", .50, 8_000),
    ("γ=0,90, buffer 8k", .90, 8_000),
    ("γ=0,99, buffer 8k", .99, 8_000),
    ("γ=0,90, buffer 24k", .90, 24_000),
)
SEEDS = (42, 84)


def load_data():
    return pd.read_pickle(ROOT / "data" / "new_version" / "rep_data.pkl")["train"]


def _make_env(data, scenario=None):
    return TwapTrackingEnv(data, scenario=scenario, look_back=60, block_threshold=50_500)


def _make_agent(env, cfg):
    return FastDDQNAgent(
        env, gamma=cfg["gamma"], epsilon=1., alpha=cfg["alpha"],
        batch_size=cfg["batch_size"], buffer_size=cfg["buffer_size"],
        hidden_neurons=cfg["hidden_neurons"],
    )


def _panel(data, seed, count):
    rng = np.random.default_rng(seed)
    days = sorted(day for day, frame in data.items() if len(frame) >= 660)
    scenarios = []
    for _ in range(count):
        day = days[rng.integers(len(days))]
        steps = int(rng.integers(400, 601))
        volume = int(steps * rng.uniform(.075, .125))
        start = int(rng.integers(60, len(data[day]) - steps + 1))
        scenarios.append(EpisodeScenario(day, start, steps, volume))
    return scenarios


def _rollout(data, scenario, agent):
    env = _make_env(data, scenario)
    agent.env = env
    agent.set_trainable(False)
    obs = env.reset()
    done = False
    while not done:
        obs, _, done, _ = env.step(agent.act(obs))

    horizon = env.episode_bins
    volumes = np.pad(env.vol_hist, (1, horizon - len(env.vol_hist)))
    fill = 100 * np.cumsum(volumes) / env.vol_care
    target = np.linspace(0., 100., horizon + 1)
    row = {
        "day": str(env.episode_day),
        "start_time": env.episode.index[0].strftime("%H:%M:%S"),
        "steps": horizon,
        "volume": env.vol_care,
        "tracking_mae_pct": float(np.abs(fill[1:] - target[1:]).mean()),
        "final_fill_pct": float(fill[-1]),
        "completion_pct_time": 100 * env.state_pos / horizon if fill[-1] == 100 else np.nan,
    }
    return row, pd.DataFrame({
        "step": np.arange(horizon + 1), "time_pct": target,
        "fill_pct": fill, "target_pct": target,
    })


def _run_trial(cfg, data, pilot=False):
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.config.experimental.enable_op_determinism()
    set_seeds(cfg["seed"])
    scenarios = _panel(data, 721 if pilot else 801, 1 if pilot else 12)
    env = _make_env(data, scenarios[0] if pilot else None)
    agent = _make_agent(env, cfg)
    fill_buffer(agent, env, cfg["buffer_size"])
    decay = (1 - cfg["min_epsilon"]) / (cfg["episodes"] * .65)
    histories = []
    best = None
    interval = 12

    for offset in range(0, cfg["episodes"], interval):
        # La evaluación cambia agent.env y desactiva la exploración.
        agent.env = env
        history = train(
            agent, env, min(interval, cfg["episodes"] - offset),
            decay, cfg["min_epsilon"], cfg["learn_after"], cfg["update_target_after"],
            verbose=False,
        )
        history["episode"] += offset + 1
        histories.append(history)
        metrics = pd.DataFrame(_rollout(data, case, agent)[0] for case in scenarios)
        mae = float(metrics["tracking_mae_pct"].mean())
        fill = float(metrics["final_fill_pct"].mean())
        complete = float(100 * (metrics["final_fill_pct"] == 100).mean())
        score = mae + .25 * (100 - fill)
        candidate = {
            **cfg, "checkpoint": int(history["episode"].iloc[-1]),
            "tracking_mae_pct": mae, "mean_fill_pct": fill,
            "complete_pct": complete, "score": score,
        }
        if best is None or score < best["score"]:
            best = candidate
            weights = agent.primary_model.get_weights()
        print(
            f'{cfg["config"]} semilla {cfg["seed"]}, ep {candidate["checkpoint"]}: '
            f'MAE {mae:.2f} pp, ejecución {fill:.2f} %, completas {complete:.0f} %', flush=True,
        )

    return best, pd.concat(histories, ignore_index=True).assign(
        config=cfg["config"], seed=cfg["seed"],
    ), weights


def run_experiment(data, results_dir=RESULTS_DIR, workers=1):
    """Entrena desde cero, calibra y guarda el checkpoint elegido."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pilot = {
        **BASE, "config": "Piloto", "gamma": 0., "buffer_size": 8_000,
        "seed": SEEDS[0], "episodes": 24,
    }
    trials = [
        {**BASE, "config": name, "gamma": gamma, "buffer_size": buffer, "seed": seed}
        for name, gamma, buffer in GRID for seed in SEEDS
    ]
    runs = [_run_trial(pilot, data, pilot=True)]
    if workers == 1:
        runs.extend(_run_trial(cfg, data) for cfg in trials)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs.extend(pool.map(_run_trial, trials, repeat(data)))

    calibration = pd.DataFrame(row for row, _, _ in runs)
    # El descuento cero aísla la recompensa inmediata como control.
    # El modelo final usa las dos redes para estimar el valor futuro.
    by_config = calibration.loc[calibration["gamma"] > 0].groupby("config")
    best_config = by_config["score"].mean().idxmin()
    chosen, _, weights = min(
        (run for run in runs if run[0]["config"] == best_config),
        key=lambda run: run[0]["score"],
    )
    agent = _make_agent(_make_env(data), chosen)
    agent.primary_model.set_weights(weights)
    agent.primary_model.save_weights(results_dir / "ddqn.weights.h5")
    calibration.to_csv(results_dir / "calibration.csv", index=False)
    pd.concat([hist for _, hist, _ in runs], ignore_index=True).to_csv(
        results_dir / "learning.csv", index=False,
    )
    (results_dir / "selection.json").write_text(
        json.dumps(chosen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return chosen


def compare_with_direct(data):
    """Compara los pesos publicados en las dos PR sobre las mismas 150 órdenes."""
    from src.training.ej2 import BASE as DIRECT_CONFIG, make_agent

    selected = json.loads((RESULTS_DIR / "selection.json").read_text(encoding="utf-8"))
    env = _make_env(data)
    agents = {
        "DDQN · diferencial": (_make_agent(env, selected), RESULTS_DIR / "ddqn.weights.h5"),
        "DDQN · directa": (
            make_agent(env, DIRECT_CONFIG), RESULTS_DIR.parent / "ej2_ddqn.weights.h5",
        ),
    }
    for agent, path in agents.values():
        agent.primary_model.load_weights(path)
        agent._refresh(agent.primary_model)

    # Mismo muestreo que el panel principal: evaluate() fija 777 + i.
    scenarios = []
    rng_state = np.random.get_state()
    try:
        for seed in range(777, 927):
            np.random.seed(seed)
            env.reset()
            start = data[env.episode_day].index.get_loc(env.episode.index[0])
            scenarios.append(EpisodeScenario(env.episode_day, start, env.episode_bins, env.vol_care))
    finally:
        np.random.set_state(rng_state)

    summary, trajectories = [], []
    for scenario_id, scenario in enumerate(scenarios, start=1):
        for policy, (agent, _) in agents.items():
            row, curve = _rollout(data, scenario, agent)
            labels = {"scenario": scenario_id, "policy": policy}
            summary.append({**labels, **row})
            trajectories.append(curve.assign(**labels))
    return pd.DataFrame(summary), pd.concat(trajectories, ignore_index=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(run_experiment(load_data(), workers=args.workers))

"""Búsqueda en rejilla de hiperparámetros del DDQN (Ejercicio 1), en paralelo.

Uso:  python -m src.training.grid_ej1  [--workers 12] [--out ejercicios/resultados]
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

GRID = {
    "gamma": [0.95, 0.99, 0.999],
    "alpha": [1e-3, 1e-4],
    "hidden_neurons": [16, 64],
    "buffer_size": [20_000, 100_000],
}
FIXED = {
    "data_path": str(ROOT / "data" / "new_version" / "rep_data.pkl"),
    "block_threshold": 50_500,      # umbral de bloque de REP (EDA §7)
    "pending_penalty_bps": 50.0,
    "explore_mode": "adaptive",
    "batch_size": 32,
    "learn_after": 8,
    "nepisodes": 400,
    "explore_frac": 0.6,
    "min_epsilon": 0.05,
    "n_eval": 150,
}
SEEDS = [0, 1]


def configs():
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        for seed in SEEDS:
            yield {**FIXED, **dict(zip(keys, values)), "seed": seed}


def main(workers: int, out: Path):
    from src.training.ej1 import run_config
    out.mkdir(parents=True, exist_ok=True)
    cfgs = list(configs())
    summaries, histories = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_config, c): c for c in cfgs}
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            summaries.append(res["summary"])
            histories.append(res["history"])
            s = res["summary"]
            print(f"[{i}/{len(cfgs)}] gamma={s['gamma']} alpha={s['alpha']} h={s['hidden_neurons']} "
                  f"buf={s['buffer_size']} seed={s['seed']} -> val_return={s['val_return']:.2f} "
                  f"compl={s['val_completed_pct']:.0f}% ({s['minutes']:.1f} min)", flush=True)
    pd.DataFrame(summaries).to_csv(out / "ej1_grid.csv", index=False)
    pd.concat(histories).to_csv(out / "ej1_grid_histories.csv.gz", index=False)
    print("guardado en", out)


BEST = {"gamma": 0.999, "alpha": 1e-3, "hidden_neurons": 64, "buffer_size": 100_000}


def stability(workers: int, out: Path):
    """Mejor configuración con 400, 800 y 1.200 episodios y 3 semillas."""
    from src.training.ej1 import run_config
    cfgs = [{**FIXED, **BEST, "nepisodes": n, "seed": s} for n in (400, 800, 1200) for s in (0, 1, 2)]
    with ProcessPoolExecutor(max_workers=min(workers, len(cfgs))) as ex:
        res = list(ex.map(run_config, cfgs))
    df = pd.DataFrame([r["summary"] for r in res])
    df.to_csv(out / "ej1_estabilidad.csv", index=False)
    print(df[["nepisodes", "seed", "val_return", "val_completed_pct", "val_pct_time_used"]].round(3).to_string())


NEURONS = [4, 8, 16, 32, 64]


def neurons(workers: int, out: Path):
    """Tamaño de la red con la mejor configuración: 4–64 neuronas × 3 semillas.

    Con solo 2 variables de estado, ¿hace falta una red de 64 neuronas por capa?
    """
    from src.training.ej1 import run_config
    cfgs = [{**FIXED, **BEST, "hidden_neurons": h, "seed": s} for h in NEURONS for s in (0, 1, 2)]
    with ProcessPoolExecutor(max_workers=min(workers, len(cfgs))) as ex:
        res = list(ex.map(run_config, cfgs))
    pd.DataFrame([r["summary"] for r in res]).to_csv(out / "ej1_neuronas.csv", index=False)
    pd.concat([r["history"] for r in res]).to_csv(out / "ej1_neuronas_histories.csv.gz", index=False)
    df = pd.DataFrame([r["summary"] for r in res])
    print(df[["hidden_neurons", "seed", "val_return", "val_completed_pct", "val_pct_time_used"]].round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--out", type=Path, default=ROOT / "ejercicios" / "resultados")
    ap.add_argument("--stability", action="store_true", help="solo la prueba de estabilidad de la mejor configuración")
    ap.add_argument("--neurons", action="store_true", help="solo la prueba de tamaño de red (4–64 neuronas)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stability:
        stability(a.workers, a.out)
    elif a.neurons:
        neurons(a.workers, a.out)
    else:
        main(a.workers, a.out)

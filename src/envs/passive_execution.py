"""Ampliación del Ejercicio 4: comprar con órdenes limitadas en vez de cruzar el spread.

En los ejercicios 1–4 cada compra cruza el spread: 1 título al ask. Aquí el agente decide lo mismo (cuándo comprar)
y solo cambia CÓMO se ejecuta cada compra:
- `cruzar`: al ask, como hasta ahora.
- `pasiva`: orden limitada. Con spread de 2 ticks o más, un tick por encima del bid (con 2 ticks, el punto medio);
  con spread de 1 tick, en el bid.
- `pasiva_deseq`: igual, pero con spread de 1 tick se cruza si hay más volumen en el bid que en el ask
  (desequilibrio > 0): el precio tiende a subir y la orden en el bid casi no se ejecutaría (sección 11).
Si la orden no se ejecuta antes de la siguiente compra del plan (N / V steps), se cancela y se cruza al ask.

¿Nos habrían ejecutado? Con `orderbook.pkl` (libro cada 5 s) y `executions.pkl` (cada operación con su lado agresor)
se reconstruye qué habría pasado con una orden de 1 título. Lo que no se ve es cada orden que entra o se cancela,
así que el puesto en la cola es incierto. Tres modelos, del más exigente al más generoso:
- `estricto`:  solo si alguien vende POR DEBAJO de nuestro precio (nos habría tocado antes, estemos donde estemos).
- `base`:      además, (1) si aparece un vendedor a nuestro precio, y (2) cuando las ventas a nuestro precio consumen
               la cola que teníamos delante. Las cancelaciones se suponen de detrás de nosotros salvo que el dato
               obligue a lo contrario (la cola visible es menor que la que teníamos delante).
- `optimista`: somos los primeros de la cola: nos ejecuta la primera venta a nuestro precio.

Convenio de los datos (comprobado en la sección 11): la fila t del libro resume [t, t+5 s) y muestra el libro al
final del intervalo; las operaciones con hora en [t, t+5 s) pertenecen a la fila t. Una orden decidida con la fila k
solo puede ejecutarse con lo que ocurre desde la fila k+1.
"""
import numpy as np
import pandas as pd

TICK = 0.005
RULES = ("cruzar", "pasiva", "pasiva_deseq")
MODELS = ("estricto", "base", "optimista")


def ticks(x):
    return np.rint(np.asarray(x, dtype=float) / TICK).astype(np.int64)


class DayBook:
    """Libro (niveles 1 y 2) y operaciones de un día, con precios en ticks."""

    def __init__(self, ob: pd.DataFrame, ex: pd.DataFrame):
        self.index = ob.index
        self.ask, self.bid, self.bid2 = ticks(ob["ask1"]), ticks(ob["bid1"]), ticks(ob["bid2"])
        self.vbid, self.vbid2 = ob["vbid1"].to_numpy(float), ob["vbid2"].to_numpy(float)
        self.vask = ob["vask1"].to_numpy(float)
        row = self.index.get_indexer(ex.index.floor("5s"))          # fila del libro de cada operación
        self.price, self.vol = ticks(ex["price"]), ex["vol"].to_numpy(float)
        self.sell = ex["bidask"].to_numpy() == "A"                  # A = venta agresiva (golpea el bid)
        rows = np.arange(len(self.index))
        self.first, self.last = np.searchsorted(row, rows, "left"), np.searchsorted(row, rows, "right")


def load_books(root) -> dict:
    """{fecha: DayBook} para los 80 días de 2019 con libro de 3 niveles y operaciones."""
    ob = pd.read_pickle(root / "data" / "new_version" / "orderbook.pkl")
    ex = pd.read_pickle(root / "data" / "new_version" / "executions.pkl")
    return {d: DayBook(ob[s][d], ex[s][d]) for s in ob for d in ob[s]}


def fill_after(book: DayBook, k: int, p: int, H: int, model: str) -> int:
    """Filas que tarda en ejecutarse una compra de 1 título a p ticks enviada al final de la fila k (0 = no en H)."""
    if model == "optimista" or p > book.bid[k]:
        ahead = 0.0                     # primeros de la cola (al mejorar el bid, el nivel es nuestro)
    elif p == book.bid[k]:
        ahead = book.vbid[k]            # entramos al final de la cola visible
    else:
        ahead = np.inf
    behind = 0.0
    for j in range(k + 1, min(k + H, len(book.ask) - 1) + 1):
        for t in range(book.first[j], book.last[j]):
            if book.sell[t]:
                if book.price[t] < p:                                   # venden por debajo de nuestro precio
                    return j - k
                if book.price[t] == p and model != "estricto":          # venden a nuestro precio: avanza la cola
                    ahead -= book.vol[t]
                    if ahead < 0:
                        return j - k
            elif book.price[t] <= p and model != "estricto":            # había un vendedor a <= p
                return j - k
        if model == "estricto":
            continue
        if book.ask[j] <= p:                                            # foto: vendedores a nuestro precio
            return j - k
        if model == "optimista":
            continue
        # cola a nuestro precio en la foto (None si el nivel queda fuera de la vista)
        if book.bid[j] == p:
            level = book.vbid[j]
        elif book.bid[j] < p:
            level = 0.0
        elif book.bid2[j] == p:
            level = book.vbid2[j]
        else:
            continue
        change = level - (ahead + behind)
        if change >= 0:
            behind += change                                            # órdenes nuevas: detrás de nosotros
        else:
            gone = min(-change, behind)                                 # cancelaciones: primero las de detrás
            behind -= gone
            ahead = max(ahead - (-change - gone), 0.0)
    return 0


def limit_price(rule: str, ask: int, bid: int, imbalance: float):
    """Precio límite en ticks, o None para cruzar."""
    if rule == "cruzar":
        return None
    if ask - bid >= 2:
        return bid + 1
    if rule == "pasiva_deseq" and imbalance > 0:
        return None
    return bid


def execute(env, book: DayBook, rule: str, model: str) -> dict:
    """Ejecuta con `rule` las compras del episodio que acaba de jugar `env` y devuelve slippage y seguimiento del plan.

    Los precios de decisión y de cruce son los del entorno (los mismos de los ejercicios 1–4); el libro de 2019 solo
    se usa para saber si la orden limitada se habría ejecutado.
    """
    N, V = env.episode_bins, env.vol_care
    H = max(1, int(round(N / V)))                                       # hasta la siguiente compra del plan
    k0 = book.index.get_loc(env.episode.index[0])
    ask, bid = ticks(env._ask), ticks(env._bid)
    vb, va = env.episode["vbid1"].to_numpy(float), env.episode["vask1"].to_numpy(float)
    prices, steps, sent, filled = [], [], 0, 0
    for t in np.flatnonzero(np.asarray(env.vol_hist) > 0):
        imb = (vb[t] - va[t]) / (vb[t] + va[t]) if vb[t] + va[t] > 0 else 0.0
        p = limit_price(rule, ask[t], bid[t], imb)
        h = min(H, N - 1 - t)
        if p is None or h <= 0:
            prices.append(ask[t]); steps.append(t)
            continue
        sent += 1
        f = fill_after(book, k0 + t, p, h, model)
        if f:
            prices.append(p); steps.append(t + f); filled += 1
        else:
            prices.append(ask[t + h]); steps.append(t + h)
    prices += [ask[N - 1]] * int(env.forced_vol)                        # lo que el agente dejó sin comprar
    steps += [N - 1] * int(env.forced_vol)
    algo_vwap = TICK * np.mean(prices)
    x = np.cumsum(np.bincount(steps, minlength=N)[:N])                  # comprado tras cada step
    e = 100 * (x - env.rho * np.arange(1, N + 1)) / V
    return {"slippage_bps": 1e4 * (algo_vwap / env.episode_vwap - 1), "mean_abs_dev_pp": np.abs(e).mean(),
            "pct_passive": 100 * sent / len(prices), "pct_filled": 100 * filled / sent if sent else np.nan}


def evaluate_execution(agent, env, books: dict, n: int, seed: int) -> pd.DataFrame:
    """Juega los n episodios de `greedy_eval` (mismas semillas, mismos episodios) y ejecuta las compras de cada uno
    con todas las reglas y modelos. Una fila por episodio, regla y modelo."""
    state = np.random.get_state()
    rows = []
    try:
        for i in range(n):
            np.random.seed(seed + i); s = env.reset(); np.random.seed(10_000_000 + seed + i)
            done = False
            while not done:
                s, _, done, _ = env.step(agent.act(s))
            summ = env.episode_summary()
            key = {"episode": i, "day": env.episode_day, "start": summ["start"], "bins": env.episode_bins,
                   "vol_care": env.vol_care, "market_vwap": env.episode_vwap, "slippage_env": summ["slippage_bps"]}
            book = books[env.episode_day]
            for rule in RULES:
                for model in (("-",) if rule == "cruzar" else MODELS):
                    rows.append({**key, "rule": rule, "model": model, **execute(env, book, rule, model)})
    finally:
        np.random.set_state(state)
    return pd.DataFrame(rows)

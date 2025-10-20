
import math
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

def initial_kmeans(latlon: np.ndarray, k: int, seed: int = 42):
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(latlon)
    return labels

def rebalance_clusters(
    latlon: np.ndarray,
    labels: np.ndarray,
    faturamento: np.ndarray,
    k: int,
    max_count: int,
    cap_por_bloco: Optional[float] = None,
    max_iters: int = 20,
    alpha: float = 0.6,
) -> np.ndarray:
    """
    Heurística de rebalanceamento p/ (a) proximidade, (b) balancear quantidade,
    (c) respeitar cap de faturamento quando definido.
    score = alpha*distancia_do_centro + (1-alpha)*faturamento_normalizado
    """
    labels = labels.copy()
    n = latlon.shape[0]
    for _ in range(max_iters):
        changed = False
        centers = np.array(
            [latlon[labels == i].mean(axis=0) if np.any(labels == i) else np.array([np.nan, np.nan]) for i in range(k)]
        )
        for i in range(k):
            idx = np.where(labels == i)[0]
            if len(idx) == 0:
                continue

            count_i = len(idx)
            fatur_i = faturamento[idx].sum() if cap_por_bloco is not None else 0.0
            overflow_count = max(0, count_i - max_count)
            overflow_fatur = max(0.0, (fatur_i - cap_por_bloco)) if cap_por_bloco is not None else 0.0

            if overflow_count <= 0 and overflow_fatur <= 1e-6:
                continue

            dists = np.linalg.norm(latlon[idx] - centers[i], axis=1)
            revs = faturamento[idx]
            dists_n = (dists - np.min(dists)) / (np.ptp(dists) + 1e-9)
            revs_n = (revs - np.min(revs)) / (np.ptp(revs) + 1e-9)
            score = alpha * dists_n + (1 - alpha) * revs_n
            order = np.argsort(-score)  # maior score = sai primeiro

            for j in order:
                if overflow_count <= 0 and overflow_fatur <= 1e-6:
                    break
                p = idx[j]

                best_c = None
                best_d = float("inf")
                for c in range(k):
                    if c == i:
                        continue
                    idx_c = np.where(labels == c)[0]
                    count_c = len(idx_c)
                    fatur_c = faturamento[idx_c].sum() if cap_por_bloco is not None else 0.0

                    if count_c >= max_count:
                        continue
                    if cap_por_bloco is not None and (fatur_c + faturamento[p]) > cap_por_bloco + 1e-6:
                        continue

                    if np.any(labels == c):
                        center_c = latlon[idx_c].mean(axis=0)
                    else:
                        center_c = latlon[p]
                    d = np.linalg.norm(latlon[p] - center_c)
                    if d < best_d:
                        best_d = d
                        best_c = c

                if best_c is not None:
                    labels[p] = best_c
                    overflow_count = max(0, overflow_count - 1)
                    if cap_por_bloco is not None:
                        overflow_fatur = max(0.0, overflow_fatur - float(faturamento[p]))
                    changed = True

        if not changed:
            break
    return labels

def balanced_capacitated_kmeans(
    df: pd.DataFrame,
    n_blocos: int,
    plus_mode: bool,
    cap_faturamento: float,
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    latlon = df[["lat", "lon"]].to_numpy()
    fatur = df["faturamento"].to_numpy(dtype=float)
    labels = initial_kmeans(latlon, n_blocos, seed=seed)
    max_count = int(math.ceil(len(df) / n_blocos))
    labels = rebalance_clusters(
        latlon, labels, fatur,
        k=n_blocos,
        max_count=max_count,
        cap_por_bloco=(cap_faturamento if plus_mode else None),
        max_iters=20, alpha=0.6
    )
    out = df.copy()
    out["bloco"] = labels
    return out, labels

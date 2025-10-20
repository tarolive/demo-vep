
import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

def haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    p1 = math.radians(lat1); p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dlambda/2)**2
    return 2*R*math.asin(math.sqrt(a))

def estimate_travel_minutes(dist_km: float, speed_kmh: float = 30.0) -> float:
    if speed_kmh <= 0: speed_kmh = 30.0
    return (dist_km / speed_kmh) * 60.0

def nearest_neighbor_order(coords: List[Tuple[float, float]], start_index: int = 0) -> List[int]:
    n = len(coords)
    if n == 0:
        return []
    unvisited = set(range(n))
    route = [start_index]; unvisited.remove(start_index)
    while unvisited:
        last = route[-1]
        best_j, best_d = None, float('inf')
        for j in unvisited:
            d = haversine_km(coords[last][0], coords[last][1], coords[j][0], coords[j][1])
            if d < best_d:
                best_d, best_j = d, j
        route.append(best_j)
        unvisited.remove(best_j)
    return route

def two_opt(route: List[int], coords: List[Tuple[float, float]]) -> List[int]:
    def dist(i, j):
        a, b = route[i], route[j]
        return haversine_km(coords[a][0], coords[a][1], coords[b][0], coords[b][1])
    improved, n = True, len(route)
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                d0 = dist(i-1, i) + dist(j, j+1)
                d1 = dist(i-1, j) + dist(i, j+1)
                if d1 + 1e-9 < d0:
                    route[i:j+1] = reversed(route[i:j+1])
                    improved = True
    return route

def tsp_order_with_start(coords: List[Tuple[float, float]], start: Tuple[float, float]) -> List[int]:
    if not coords:
        return []
    dists = [haversine_km(start[0], start[1], c[0], c[1]) for c in coords]
    start_index = int(np.argmin(dists))
    route = nearest_neighbor_order(coords, start_index=start_index)
    route = two_opt(route, coords)
    return route

def route_stats_for_block(
    df_blk: pd.DataFrame,
    start_lat: float,
    start_lon: float,
    speed_kmh: float,
) -> Dict:
    coords = list(df_blk[["lat", "lon"]].itertuples(index=False, name=None))
    order = tsp_order_with_start(coords, (start_lat, start_lon))
    visits = df_blk.iloc[order].reset_index(drop=True)

    total_travel_min = 0.0
    times = []
    cur_lat, cur_lon = start_lat, start_lon
    for _, row in visits.iterrows():
        d = haversine_km(cur_lat, cur_lon, row.lat, row.lon)
        t = estimate_travel_minutes(d, speed_kmh)
        total_travel_min += t
        times.append({
            "id": row["id"], "nome": row["nome"],
            "dist_km": d, "travel_min": t,
            "service_min": float(row.get("tempo_atendimento_min", 0.0)),
            "faturamento": float(row.get("faturamento", 0.0)),
            "lat": row["lat"], "lon": row["lon"],
        })
        cur_lat, cur_lon = row.lat, row.lon

    back_d = haversine_km(cur_lat, cur_lon, start_lat, start_lon)
    back_t = estimate_travel_minutes(back_d, speed_kmh)
    total_travel_min += back_t

    total_service_min = float(visits["tempo_atendimento_min"].sum()) if "tempo_atendimento_min" in visits else 0.0
    return {
        "order_df": pd.DataFrame(times),
        "total_travel_min": total_travel_min,
        "return_travel_min": back_t,
        "total_service_min": total_service_min,
        "total_minutes": total_travel_min + total_service_min,
    }

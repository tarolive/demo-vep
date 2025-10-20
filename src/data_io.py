
import numpy as np
import pandas as pd

ORIG_ID_CANDIDATES = ["cd_cliente", "id", "codigo_cliente", "cliente_id"]
ORIG_LAT_CANDIDATES = ["nr_latitude", "lat", "latitude"]
ORIG_LON_CANDIDATES = ["nr_longitude", "lon", "longitude"]
NAME_CANDIDATES = ["nome", "nm_cliente", "ds_cliente", "name"]

OPTIONAL_COLUMNS = ["faturamento", "tempo_atendimento_min", "itens"]

def _pick_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def load_clients(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accept a DataFrame in the customer's original schema and create normalized columns:
      - id  <- cd_cliente (preferred) or id/...
      - lat <- nr_latitude (preferred) or lat/latitude
      - lon <- nr_longitude (preferred) or lon/longitude
      - nome (if missing, derive from any name-like column or from id)
    Keeps original columns intact.
    Also fills optional demo fields when missing.
    """
    df = df.copy()

    id_col = _pick_col(df, ORIG_ID_CANDIDATES)
    lat_col = _pick_col(df, ORIG_LAT_CANDIDATES)
    lon_col = _pick_col(df, ORIG_LON_CANDIDATES)
    nome_col = _pick_col(df, NAME_CANDIDATES)

    if id_col is None:
        raise ValueError("Coluna de ID não encontrada. Esperado 'cd_cliente' (preferencial) ou 'id'.")
    if lat_col is None or lon_col is None:
        raise ValueError("Colunas de coordenadas não encontradas. Esperado 'nr_latitude' e 'nr_longitude'.")

    # Normalized columns used by the pipeline
    df["id"] = df[id_col]
    df["lat"] = df[lat_col].astype(float)
    df["lon"] = df[lon_col].astype(float)

    if nome_col is not None:
        df["nome"] = df[nome_col].astype(str)
    else:
        df["nome"] = df["id"].astype(str)

    # Optional demo fields
    rng = np.random.default_rng(42)
    if "faturamento" not in df.columns or df["faturamento"].isna().all():
        vals = np.clip(np.abs(rng.normal(1500, 600, len(df))), 0, 5000).round(2)
        df["faturamento"] = vals
    else:
        df["faturamento"] = df["faturamento"].fillna(
            np.clip(np.abs(rng.normal(1500, 600, len(df))), 0, 5000).round(2)
        ).astype(float)

    if "tempo_atendimento_min" not in df.columns or df["tempo_atendimento_min"].isna().all():
        df["tempo_atendimento_min"] = rng.integers(15, 45, size=len(df))
    else:
        df["tempo_atendimento_min"] = df["tempo_atendimento_min"].fillna(
            pd.Series(rng.integers(15, 45, size=len(df)))
        ).astype(int)

    if "itens" not in df.columns or df["itens"].isna().all():
        df["itens"] = rng.integers(1, 20, size=len(df)).astype(int)
    else:
        df["itens"] = df["itens"].fillna(pd.Series(rng.integers(1, 20, size=len(df)))).astype(int)

    return df

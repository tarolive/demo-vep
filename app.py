
import numpy as np
import pandas as pd
import streamlit as st

from src.data_io import load_clients
from src.clustering import balanced_capacitated_kmeans
from src.routing import route_stats_for_block
from src.map_ui import interactive_map, draw_route_map

st.set_page_config(page_title="POC Planejamento de Rotas", layout="wide")
st.title("POC — Agrupamento de Clientes & Rotas")

st.caption(
    "Carregue uma planilha de clientes (id, nome, lat, lon, faturamento?, tempo_atendimento_min?, itens?). "
    "Clique no mapa para definir a posição do vendedor. A aplicação agrupa clientes em blocos equilibrados "
    "e traça a melhor ordem de visita para o bloco selecionado."
)

# Sidebar
st.sidebar.header("Parâmetros")
periodicidade = st.sidebar.selectbox("Periodicidade", ["Semanal (5 blocos)", "Quinzenal (10 blocos)"])
n_blocos = 5 if periodicidade.startswith("Semanal") else 10

plus_mode = st.sidebar.checkbox("Ativar cenário PLUS (cap de faturamento por bloco)", value=True)
cap_fatur = st.sidebar.number_input("Cap de faturamento por bloco (R$)", min_value=1000.0, max_value=50000.0, value=10000.0, step=500.0)

velocidade = st.sidebar.slider("Velocidade média (km/h) p/ deslocamentos", min_value=10, max_value=80, value=30)
tempo_disponivel = st.sidebar.number_input("Tempo disponível por dia/bloco (min)", min_value=60, max_value=12*60, value=7*60, step=15)

st.sidebar.markdown("---")
st.sidebar.subheader("Dados")
uploaded = st.sidebar.file_uploader("Envie a planilha (CSV ou Excel)", type=["csv", "xlsx", "xls"])
generate_demo = st.sidebar.button("Gerar dados DEMO (região SP)")

rng = np.random.default_rng(42)
if uploaded is not None:
    if uploaded.name.lower().endswith(".csv"):
        df_raw = pd.read_csv(uploaded)
    else:
        df_raw = pd.read_excel(uploaded)
elif generate_demo:
    base_lat, base_lon = -23.5505, -46.6333
    n_demo = 200
    lats = base_lat + rng.normal(0, 0.12, n_demo)
    lons = base_lon + rng.normal(0, 0.12, n_demo)
    df_raw = pd.DataFrame({
        "id": np.arange(1, n_demo+1),
        "nome": [f"Cliente {i}" for i in range(1, n_demo+1)],
        "lat": lats, "lon": lons,
    })
else:
    try:
        df_raw = pd.read_csv("sample_clientes.csv")
        st.info("Usando `sample_clientes.csv` como exemplo (adicione sua planilha na barra lateral para usar dados reais).")
    except Exception:
        df_raw = None

if df_raw is None:
    st.warning("Envie uma planilha ou clique em **Gerar dados DEMO** para continuar.")
    st.stop()

try:
    df = load_clients(df_raw)
except Exception as e:
    st.error(f"Erro preparando dados: {e}")
    st.stop()

st.success(f"{len(df)} clientes carregados.")
with st.expander("👀 Visualizar primeiras linhas"):
    st.dataframe(df.head(20), use_container_width=True)

# Clustering
df_clusters, labels = balanced_capacitated_kmeans(
    df, n_blocos=n_blocos, plus_mode=plus_mode, cap_faturamento=cap_fatur
)

# Escolha do bloco
st.sidebar.markdown("---")
bloco_sel = st.sidebar.number_input("Bloco para visualizar rota", min_value=0, max_value=n_blocos-1, value=0, step=1)

# Mapa / clique vendedor
st.subheader("📍 Mapa — clique para definir a posição do vendedor")
default_center = [df["lat"].mean(), df["lon"].mean()]

try:
    last_clicked = interactive_map(df_clusters, n_blocos, default_center, height=580)
except Exception as e:
    st.warning("Folium/streamlit-folium não instalados. Instale-os para interagir com o mapa.")
    st.stop()

if last_clicked is None:
    st.info("Clique no mapa para definir a posição inicial do vendedor.")
    st.stop()

vendedor_lat = last_clicked["lat"]
vendedor_lon = last_clicked["lng"]
st.success(f"Vendedor em: ({vendedor_lat:.5f}, {vendedor_lon:.5f})")

# Rota
df_blk = df_clusters[df_clusters["bloco"] == bloco_sel].copy()
if df_blk.empty:
    st.warning("Bloco selecionado está vazio.")
    st.stop()

stats = route_stats_for_block(df_blk, vendedor_lat, vendedor_lon, speed_kmh=float(velocidade))
ordem = stats["order_df"]

total_min = stats["total_minutes"]
ok = total_min <= tempo_disponivel
st.markdown(
    f"**Resumo bloco {bloco_sel}:** {len(df_blk)} clientes | "
    f"Faturamento total R$ {df_blk['faturamento'].sum():,.2f} | "
    f"Tempo viagem {stats['total_travel_min']:.0f} min | "
    f"Tempo serviço {stats['total_service_min']:.0f} min | "
    f"**Total {total_min:.0f} min** "
    + ("✅ dentro do tempo disponível" if ok else "⚠️ excede o tempo disponível")
)

st.subheader("📋 Ordem de visita (do ponto clicado)")
st.dataframe(
    ordem[["id", "nome", "dist_km", "travel_min", "service_min", "faturamento", "lat", "lon"]],
    use_container_width=True
)

# Desenhar rota
try:
    draw_route_map(ordem, vendedor_lat, vendedor_lon, zoom=12, height=520)
except Exception:
    st.info("Instale folium e streamlit-folium para visualizar a rota no mapa.")

# Export
st.sidebar.markdown("---")

# Export (preserve original column names when present)
id_col_exp = "cd_cliente" if "cd_cliente" in df_clusters.columns else "id"
lat_col_exp = "nr_latitude" if "nr_latitude" in df_clusters.columns else "lat"
lon_col_exp = "nr_longitude" if "nr_longitude" in df_clusters.columns else "lon"

export_cols = [id_col_exp]
if "nome" in df_clusters.columns:
    export_cols += ["nome"]
export_cols += [lat_col_exp, lon_col_exp]

for extra in ["faturamento", "tempo_atendimento_min", "itens", "bloco"]:
    if extra in df_clusters.columns:
        export_cols.append(extra)

csv_assign = df_clusters[export_cols].to_csv(index=False).encode("utf-8")
st.sidebar.download_button("⬇️ Baixar atribuição de blocos (CSV)", data=csv_assign, file_name="blocos_clientes.csv", mime="text/csv")

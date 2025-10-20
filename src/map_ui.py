
from typing import Optional
import colorsys

import folium
from streamlit_folium import st_folium

def color_for(i: int, total: int) -> str:
    hue = (i / max(1, total))
    r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
    return '#%02x%02x%02x' % (int(r*255), int(g*255), int(b*255))

def add_cluster_points(m, df, n_blocos: int):
    for i in range(n_blocos):
        sub = df[df["bloco"] == i]
        for _, r in sub.iterrows():
            folium.CircleMarker(
                location=[r["lat"], r["lon"]],
                radius=4,
                color=color_for(i, n_blocos),
                fill=True,
                fill_opacity=0.85,
                popup=f"#{int(r['id'])} — {r['nome']} (R${float(r['faturamento']):.2f}) | t={int(r['tempo_atendimento_min'])}min | bloco {i}",
            ).add_to(m)
    return m

def interactive_map(df, n_blocos: int, center, height: int = 580):
    m = folium.Map(location=center, zoom_start=11)
    add_cluster_points(m, df, n_blocos)
    st_map = st_folium(m, height=height, width=None, returned_objects=["last_clicked"])
    last_clicked = st_map.get("last_clicked")
    return last_clicked

def draw_route_map(order_df, start_lat, start_lon, zoom: int = 12, height: int = 520):
    m2 = folium.Map(location=[start_lat, start_lon], zoom_start=zoom)
    folium.Marker(location=[start_lat, start_lon], tooltip="Vendedor (start)", icon=folium.Icon(color="red")).add_to(m2)
    path = [(start_lat, start_lon)]
    for _, r in order_df.iterrows():
        folium.CircleMarker(location=[r["lat"], r["lon"]], radius=5, color="blue", fill=True).add_to(m2)
        path.append((r["lat"], r["lon"]))
    path.append((start_lat, start_lon))
    folium.PolyLine(locations=path, opacity=0.8).add_to(m2)
    st_folium(m2, height=height, width=None)

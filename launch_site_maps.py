"""Folium launch site maps. Usage: python launch_site_maps.py <data_dir> <output_dir>"""
import sys
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import folium
import pandas as pd
from folium.features import DivIcon
from folium.plugins import MarkerCluster

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
geo = pd.read_csv(DATA / "geo.csv")
sites = geo.groupby("Launch Site", as_index=False)[["Lat", "Long"]].first()


def label(text, color="#D55E00"):
    return DivIcon(icon_size=(170, 20), icon_anchor=(0, 0),
                   html=f'<div style="font-size:15px;font-weight:bold;color:{color};white-space:nowrap">{text}</div>')


def distance(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6373.0 * asin(sqrt(a))


# Map 1: all launch sites
m = folium.Map(location=[32, -99], zoom_start=5)
offsets = {"CCAFS LC-40": 0.9, "CCAFS SLC-40": 0.1, "KSC LC-39A": -0.7, "VAFB SLC-4E": 0.2}
for s in sites.itertuples(index=False):
    folium.Circle([s.Lat, s.Long], radius=1000, color="#D55E00", fill=True).add_to(m)
    folium.CircleMarker([s.Lat, s.Long], radius=7, color="#D55E00", fill=True, popup=s[0]).add_to(m)
    folium.Marker([s.Lat + offsets[s[0]], s.Long + 0.5], icon=label(s[0])).add_to(m)
m.save(OUT / "map1.html")

# Map 2: launch outcomes in marker clusters (green = success, red = failure)
m = folium.Map(location=[28.5685, -80.612], zoom_start=13)
cluster = MarkerCluster(options={"disableClusteringAtZoom": 18}).add_to(m)
for r in geo.itertuples(index=False):
    color = "green" if r[10] == 1 else "red"
    folium.Marker([r.Lat, r.Long], icon=folium.Icon(color="white", icon_color=color)).add_to(cluster)
for s in sites.itertuples(index=False):
    folium.Circle([s.Lat, s.Long], radius=100, color="#D55E00", fill=True).add_to(m)
m.save(OUT / "map2.html")

# Map 2b: every launch of one site, spread around the pad
for name in ("KSC LC-39A", "CCAFS LC-40"):
    rows = geo[geo["Launch Site"] == name]
    lat, lon = map(float, rows[["Lat", "Long"]].iloc[0])
    m = folium.Map(location=[lat, lon], zoom_start=17)
    for i, r in enumerate(rows.itertuples(index=False)):
        folium.Marker([lat + 0.0011 - 0.0009 * (i // 7), lon - 0.0021 + 0.0007 * (i % 7)],
                      icon=folium.Icon(color="green" if r[10] == 1 else "red")).add_to(m)
    m.save(OUT / f"map_{name.split()[0].lower()}.html")

# Map 3: distances from CCAFS SLC-40 to its surroundings
lat, lon = map(float, sites.set_index("Launch Site").loc["CCAFS SLC-40"])
POINTS = {"Coastline": (28.56319, -80.56785), "Highway": (28.56312, -80.57075), "Railway": (28.57206, -80.58525)}
CITY = {"Melbourne": (28.10473, -80.64531)}
m = folium.Map(location=[28.5665, -80.5765], zoom_start=16)
folium.Marker([lat, lon], popup="CCAFS SLC-40").add_to(m)
folium.Marker([lat - 0.0003, lon - 0.0035], icon=label("CCAFS SLC-40", "#000")).add_to(m)
shift = {"Coastline": 0.0012, "Highway": -0.0008, "Railway": 0.0008}
for name, (plat, plon) in POINTS.items():
    km = distance(lat, lon, plat, plon)
    print(f"{name}: {km:.2f} km")
    folium.PolyLine([[lat, lon], [plat, plon]], color="#0072B2", weight=3).add_to(m)
    folium.CircleMarker([plat, plon], radius=6, color="#D55E00", fill=True).add_to(m)
    folium.Marker([plat + shift[name], plon - 0.0005], icon=label(f"{name}: {km:.2f} km")).add_to(m)
for name, (plat, plon) in CITY.items():
    print(f"{name}: {distance(lat, lon, plat, plon):.2f} km")
m.save(OUT / "map3.html")

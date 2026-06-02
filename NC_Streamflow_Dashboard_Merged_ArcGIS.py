# NC_Streamflow_Dashboard_Merged.py
# Best-of-both merge:
#   File 1: basemap selector, county/watershed filters, rich popups w/ USGS link,
#            robust NC boundary filter (name + fips + id), status messages
#   File 2: MarkerCluster (spiders at zoom 10, no hover coverage ring)

import time
import requests
import pandas as pd
import numpy as np
import streamlit as st
import folium
import plotly.graph_objects as go
from datetime import datetime, timedelta
from dataretrieval import nwis
from streamlit_folium import st_folium
from folium.plugins import Fullscreen, MarkerCluster
from streamlit_autorefresh import st_autorefresh

import json
from datetime import timezone

try:
    from arcgis.gis import GIS
    from arcgis.features import FeatureLayerCollection
    ARCGIS_AVAILABLE = True
except Exception:
    ARCGIS_AVAILABLE = False



# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(page_title="NC Streamflow Dashboard", layout="wide")

st.title("North Carolina Streamflow Dashboard")

st.sidebar.header("Controls")


# ==========================================================
# AUTO REFRESH
# ==========================================================

refresh_minutes = st.sidebar.slider("Auto Refresh (minutes)", 1, 1440, 60)

st_autorefresh(interval=refresh_minutes * 60 * 1000, key="refresh")

if st.sidebar.button("Refresh Data"):
    st.cache_data.clear()
    st.rerun()

metric_choice = st.sidebar.selectbox(
    "Metric", ["Current Flow", "7-Day", "14-Day", "28-Day"]
)


# ==========================================================
# GIS / MAP CONTROLS
# ==========================================================

BASEMAP_TILES = {
    "ESRI Topographic": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        "Esri",
    ),
    "CartoDB Positron": (
        "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        "© OpenStreetMap contributors © CARTO",
    ),
    "OpenStreetMap": (
        "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        "Map data © OpenStreetMap contributors",
    ),
    "CartoDB Dark": (
        "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
        "© OpenStreetMap contributors © CARTO",
    ),
    "Terrain": (
        "https://stamen-tiles-{s}.a.ssl.fastly.net/terrain/{z}/{x}/{y}.jpg",
        "Map tiles by Stamen Design, CC BY 3.0 — Map data © OpenStreetMap",
    ),
    "Esri Satellite": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "Esri",
    ),
}

basemap = st.sidebar.selectbox("Basemap", list(BASEMAP_TILES.keys()))

show_boundary = st.sidebar.checkbox("Show NC Boundary", value=True)
show_huc8     = st.sidebar.checkbox("Show HUC8 Watersheds", value=True)
show_huc12    = st.sidebar.checkbox("Show HUC12 Watersheds", value=False)
show_streams  = st.sidebar.checkbox("Show NHD Streams", value=True)
use_cluster   = st.sidebar.checkbox("Cluster Markers", value=True)


# ==========================================================
# FLOW CLASSIFICATION
# ==========================================================

def classify(value, series, metric_name):
    s = series.dropna()
    if len(s) == 0:
        return "No Data"

    percentile = (s < value).sum() / len(s) * 100

    if value <= s.min():
        return f"All Time Low for this {metric_name}"
    elif percentile < 10:
        return f"Much Below Normal for this {metric_name}"
    elif percentile < 25:
        return f"Below Normal for this {metric_name}"
    elif percentile <= 75:
        return f"Normal for this {metric_name}"
    elif percentile <= 90:
        return f"Above Normal for this {metric_name}"
    elif value >= s.max():
        return f"All Time High for this {metric_name}"
    else:
        return f"Much Above Normal for this {metric_name}"


# ==========================================================
# CATEGORY COLORS
# ==========================================================

def category_color(category):
    if "All Time Low"  in category: return "black"
    if "Much Below"    in category: return "red"
    if "Below Normal"  in category: return "orange"
    if "Normal"        in category: return "green"
    if "Above Normal"  in category: return "lightblue"
    if "Much Above"    in category: return "blue"
    if "All Time High" in category: return "purple"
    return "gray"


# ==========================================================
# LOAD STREAMFLOW DATA
# ==========================================================

@st.cache_data(ttl=86400, show_spinner=False)
def load_data():
    today = datetime.today()

    sites = nwis.what_sites(stateCd="NC", parameterCd="00060", siteType="ST")

    if isinstance(sites, tuple):
        sites = sites[0]

    sites = sites.drop_duplicates(subset="site_no")

    rows = []

    for _, r in sites.iterrows():
        try:
            site = r.site_no

            df = nwis.get_record(
                sites=site,
                service="dv",
                start=(today - timedelta(days=90)).strftime("%Y-%m-%d"),
                parameterCd="00060",
            )

            if df.empty:
                continue

            flow_col = [c for c in df.columns if "00060" in c][0]
            df = df.rename(columns={flow_col: "flow"})

            rows.append({
                "Station":      site,
                "Name":         r.station_nm,
                "Lat":          r.dec_lat_va,
                "Lon":          r.dec_long_va,
                "Current Flow": df.flow.iloc[-1],
                "7-Day":        df.flow.tail(7).mean(),
                "14-Day":       df.flow.tail(14).mean(),
                "28-Day":       df.flow.tail(28).mean(),
                "County":       "Unknown",
                "HUC":          "Unknown",
            })

        except Exception:
            pass

    return pd.DataFrame(rows)


# ==========================================================
# CLASSIFICATION COLUMNS
# ==========================================================

def classify_df(df):
    """Compute category columns for all four metrics."""
    df = df.copy()
    metric_map = {
        "Current Flow": "CurrentCat",
        "7-Day":        "7cat",
        "14-Day":       "14cat",
        "28-Day":       "28cat",
    }
    for metric, col in metric_map.items():
        df[col] = df[metric].apply(
            lambda v: classify(v, df[metric], metric) if pd.notna(v) else "No Data"
        )
    return df


# ==========================================================
# NC BOUNDARY
# ==========================================================

@st.cache_data(ttl=86400, show_spinner=False)
def load_nc_boundary():
    """Fetch NC state boundary GeoJSON from PublicaMundi mirror."""
    url = (
        "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/"
        "master/data/geojson/us-states.json"
    )
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        geojson = r.json()
        # Match by name, FIPS id string, or numeric fips field
        nc_features = [
            f for f in geojson["features"]
            if f["properties"].get("name") == "North Carolina"
            or f["properties"].get("id")   == "37"
            or f["properties"].get("fips") == "37"
        ]
        return {"type": "FeatureCollection", "features": nc_features}
    except Exception:
        return None


# ==========================================================
# LOAD DATA + PROGRESS
# ==========================================================

progress = st.progress(0)
status   = st.empty()
status.info("Loading USGS stations…")

for i in range(20):
    progress.progress((i + 1) / 20)
    time.sleep(0.03)

df = load_data()

progress.empty()
status.success(f"{len(df)} stations loaded")

if df.empty:
    st.stop()

df = classify_df(df)


# ==========================================================
# SIDEBAR FILTERS
# ==========================================================

county         = st.sidebar.multiselect("County",    sorted(df.County.unique()))
watershed      = st.sidebar.multiselect("Watershed", sorted(df.HUC.unique()))
station_search = st.sidebar.text_input("Search Station")

filtered = df.copy()

if county:
    filtered = filtered[filtered.County.isin(county)]

if watershed:
    filtered = filtered[filtered.HUC.isin(watershed)]

if station_search:
    filtered = filtered[
        filtered.Name.str.contains(station_search, case=False, na=False)
    ]

metric_to_cat = {
    "Current Flow": "CurrentCat",
    "7-Day":        "7cat",
    "14-Day":       "14cat",
    "28-Day":       "28cat",
}
map_col = metric_to_cat[metric_choice]


# ==========================================================
# BUILD MAP
# ==========================================================

tile_url, tile_attr = BASEMAP_TILES[basemap]

m = folium.Map(
    location=[35.5, -79.0],
    zoom_start=7,
    tiles=tile_url,
    attr=tile_attr,
)
Fullscreen().add_to(m)

# NHD Streams overlay
if show_streams:
    folium.TileLayer(
        tiles=(
            "https://basemap.nationalmap.gov/arcgis/rest/services/"
            "USGSHydroCached/MapServer/tile/{z}/{y}/{x}"
        ),
        attr="USGS National Map",
        overlay=True,
        name="NHD Streams",
    ).add_to(m)

# HUC8 watershed boundaries
if show_huc8:
    folium.WmsTileLayer(
        url="https://hydro.nationalmap.gov/arcgis/services/wbd/MapServer/WMSServer?",
        layers="2",
        fmt="image/png",
        transparent=True,
        attr="USGS NHD",
        name="HUC8 Watersheds",
        overlay=True,
    ).add_to(m)

# HUC12 watershed boundaries
if show_huc12:
    folium.WmsTileLayer(
        url="https://hydro.nationalmap.gov/arcgis/services/wbd/MapServer/WMSServer?",
        layers="4",
        fmt="image/png",
        transparent=True,
        attr="USGS NHD",
        name="HUC12 Watersheds",
        overlay=True,
    ).add_to(m)

# NC state boundary
if show_boundary:
    nc_boundary = load_nc_boundary()
    if nc_boundary and nc_boundary["features"]:
        folium.GeoJson(
            nc_boundary,
            name="NC Boundary",
            style_function=lambda _: {
                "color":       "#1a1aff",
                "weight":      3,
                "fillOpacity": 0,
                "dashArray":   "6 4",
            },
            tooltip="North Carolina",
        ).add_to(m)


# ==========================================================
# MARKER LAYER  (clustered or plain, user's choice)
# ==========================================================

if use_cluster:
    marker_layer = MarkerCluster(
        name="USGS Stations",
        disableClusteringAtZoom=10,
        spiderfyOnMaxZoom=True,
        showCoverageOnHover=False,
    )
    marker_layer.add_to(m)
else:
    marker_layer = m   # add markers directly to map


# ==========================================================
# STATION MARKERS
# ==========================================================

for _, r in filtered.iterrows():
    cat = r[map_col]
    if pd.isna(cat):
        continue

    color = category_color(cat)

    popup_html = f"""
    <b>{r['Name']}</b><br><br>
    <b>Station:</b> {r['Station']}<br><br>
    <b>Current Flow:</b> {round(r['Current Flow'], 2)} cfs<br>
    <b>Current Classification:</b><br>{r['CurrentCat']}<br><br>
    <b>7-Day Average:</b> {round(r['7-Day'], 2)} cfs<br>
    <b>7-Day Classification:</b><br>{r['7cat']}<br><br>
    <b>14-Day Average:</b> {round(r['14-Day'], 2)} cfs<br>
    <b>14-Day Classification:</b><br>{r['14cat']}<br><br>
    <b>28-Day Average:</b> {round(r['28-Day'], 2)} cfs<br>
    <b>28-Day Classification:</b><br>{r['28cat']}<br><br>
    <a href='https://waterdata.usgs.gov/monitoring-location/{r["Station"]}/'
       target='_blank'>Open USGS Station Page</a>
    """

    folium.CircleMarker(
        location=[r["Lat"], r["Lon"]],
        radius=6,
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=0.85,
        popup=folium.Popup(popup_html, max_width=400),
        tooltip=r["Name"],
    ).add_to(marker_layer)

folium.LayerControl().add_to(m)

st_folium(m, width=1400, height=700)


# ==========================================================
# HYDROGRAPH
# ==========================================================

if not filtered.empty:
    selected = st.selectbox("Hydrograph Station", filtered.Name)

    station_id = filtered[filtered.Name == selected].Station.iloc[0]

    hydro = nwis.get_record(
        sites=station_id,
        service="dv",
        start=(datetime.today() - timedelta(days=90)).strftime("%Y-%m-%d"),
        parameterCd="00060",
    )

    if not hydro.empty:
        flow_col = [c for c in hydro.columns if "00060" in c][0]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=hydro.index, y=hydro[flow_col], name="Flow (cfs)")
        )
        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Flow (cfs)",
            title=f"90-Day Hydrograph — {selected}",
        )
        st.plotly_chart(fig, use_container_width=True)


# ==========================================================
# DATA TABLE + DOWNLOAD
# ==========================================================

st.dataframe(filtered)

st.download_button(
    "Download CSV",
    filtered.to_csv(index=False),
    "nc_streamflow.csv",
)

m.save("NC_Streamflow_Map_Merged_ArcGIS_06022026.html")

# ==========================================================
# ARCGIS FEATURE LAYER — Publish & Sync
# ==========================================================

st.divider()
st.subheader("ArcGIS Feature Layer Sync")

if ARCGIS_AVAILABLE:

    try:
        agis_cfg = st.secrets["arcgis"]
        AGO_URL  = agis_cfg["url"]
        AGO_USER = agis_cfg["username"]
        AGO_PASS = agis_cfg["password"]
        AGO_ITEM = agis_cfg.get("item_id", "").strip()

        @st.cache_resource(show_spinner=False)
        def get_gis(url, username, password):
            return GIS(url, username, password)

        def df_to_feature_set(df):
            features = []
            valid_df = df[df["Lat"].notna() & df["Lon"].notna()].copy()

            for _, row in valid_df.iterrows():
                features.append({
                    "geometry": {
                        "x": row["Lon"],
                        "y": row["Lat"],
                        "spatialReference": {"wkid": 4326}
                    },
                    "attributes": {
                        "station_id": str(row["Station"]),
                        "station_name": str(row["Name"]),
                        "county": str(row.get("County", "Unknown")),
                        "huc12": str(row.get("HUC", "Unknown")),
                        "current_flow": float(row["Current Flow"]) if pd.notna(row["Current Flow"]) else None,
                        "flow_7day": float(row["7-Day"]) if pd.notna(row["7-Day"]) else None,
                        "flow_14day": float(row["14-Day"]) if pd.notna(row["14-Day"]) else None,
                        "flow_28day": float(row["28-Day"]) if pd.notna(row["28-Day"]) else None,
                        "current_cat": str(row["CurrentCat"]),
                        "cat_7day": str(row["7cat"]),
                        "cat_14day": str(row["14cat"]),
                        "cat_28day": str(row["28cat"]),
                        "last_updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                    }
                })
            return features

        st.info("ArcGIS Sync module loaded. Configure [arcgis] credentials in secrets.toml.")
    except Exception:
        st.info("ArcGIS credentials not configured.")
else:
    st.warning("Install arcgis package to enable ArcGIS publishing.")


m.save("NC_Streamflow_Map_Merged_06022026.html")

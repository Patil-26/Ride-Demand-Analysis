"""
analyse.py
Full DS analysis: EDA charts + KMeans hotspot clustering + Folium heatmap.
Run AFTER generate_data.py  (or it will auto-generate the data).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import folium
from folium.plugins import HeatMap
import warnings
warnings.filterwarnings("ignore")

# ── colour palette ──────────────────────────────────────────────────────────
PALETTE   = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7",
             "#DDA0DD", "#98D8C8", "#F7DC6F", "#BB8FCE", "#85C1E9"]
BG_COLOR  = "#0D1117"
GRID_COLOR = "#21262D"
TEXT_COLOR = "#E6EDF3"
ACCENT    = "#FF6B6B"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor":   BG_COLOR,
    "axes.edgecolor":   GRID_COLOR,
    "axes.labelcolor":  TEXT_COLOR,
    "xtick.color":      TEXT_COLOR,
    "ytick.color":      TEXT_COLOR,
    "text.color":       TEXT_COLOR,
    "grid.color":       GRID_COLOR,
    "font.family":      "DejaVu Sans",
})

os.makedirs("outputs", exist_ok=True)

# ── 1. Load / generate data ─────────────────────────────────────────────────
if not os.path.exists("rides.csv"):
    from generate_data import generate_rides
    df = generate_rides()
else:
    df = pd.read_csv("rides.csv", parse_dates=["timestamp"])

print(f"📊 Dataset: {len(df):,} rides | columns: {list(df.columns)}")


# ═══════════════════════════════════════════════════════════════════════════
# CHART 1 – Rides per Hour (24-h demand curve)
# ═══════════════════════════════════════════════════════════════════════════
hourly = df.groupby("hour").size().reset_index(name="rides")

fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(hourly["hour"], hourly["rides"],
              color=[ACCENT if h in [8,9,17,18,19] else "#4ECDC4" for h in hourly["hour"]],
              edgecolor="none", width=0.8)
ax.set_xlabel("Hour of Day", fontsize=12)
ax.set_ylabel("Number of Rides", fontsize=12)
ax.set_title("🕐  Ride Demand by Hour of Day", fontsize=15, pad=14, fontweight="bold")
ax.set_xticks(range(24))
ax.set_xticklabels([f"{h:02d}:00" for h in range(24)], rotation=45, ha="right", fontsize=8)
ax.grid(axis="y", alpha=0.3)
peak = mpatches.Patch(color=ACCENT,  label="Peak hours")
off  = mpatches.Patch(color="#4ECDC4", label="Off-peak")
ax.legend(handles=[peak, off], loc="upper left", facecolor=BG_COLOR, edgecolor=GRID_COLOR)
plt.tight_layout()
plt.savefig("outputs/01_hourly_demand.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅  Saved 01_hourly_demand.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART 2 – Rides per Day of Week
# ═══════════════════════════════════════════════════════════════════════════
day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
daily = df.groupby("day_of_week").size().reindex(day_order).reset_index(name="rides")

fig, ax = plt.subplots(figsize=(10, 5))
colors_d = [PALETTE[i % len(PALETTE)] for i in range(7)]
ax.bar(daily["day_of_week"], daily["rides"], color=colors_d, edgecolor="none")
ax.set_xlabel("Day of Week", fontsize=12)
ax.set_ylabel("Number of Rides", fontsize=12)
ax.set_title("📅  Ride Volume by Day of Week", fontsize=15, pad=14, fontweight="bold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/02_daily_demand.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅  Saved 02_daily_demand.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART 3 – Fare distribution
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].hist(df["fare_usd"], bins=40, color="#4ECDC4", edgecolor="none", alpha=0.85)
axes[0].set_xlabel("Fare (USD)", fontsize=12)
axes[0].set_ylabel("Count", fontsize=12)
axes[0].set_title("Fare Distribution", fontsize=13, fontweight="bold")
axes[0].grid(alpha=0.3)
axes[0].axvline(df["fare_usd"].mean(), color=ACCENT, linewidth=2, linestyle="--",
                label=f"Mean: ${df['fare_usd'].mean():.1f}")
axes[0].legend(facecolor=BG_COLOR)

avg_fare_hour = df.groupby("hour")["fare_usd"].mean()
axes[1].plot(avg_fare_hour.index, avg_fare_hour.values,
             color=ACCENT, linewidth=2.5, marker="o", markersize=4)
axes[1].fill_between(avg_fare_hour.index, avg_fare_hour.values,
                     alpha=0.15, color=ACCENT)
axes[1].set_xlabel("Hour of Day", fontsize=12)
axes[1].set_ylabel("Avg Fare (USD)", fontsize=12)
axes[1].set_title("Average Fare by Hour", fontsize=13, fontweight="bold")
axes[1].grid(alpha=0.3)

fig.suptitle("💰  Fare Analytics", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("outputs/03_fare_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅  Saved 03_fare_analysis.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART 4 – Top Pickup Zones (hotspot_name)
# ═══════════════════════════════════════════════════════════════════════════
zone_counts = df["hotspot_name"].value_counts()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(zone_counts.index, zone_counts.values,
               color=[PALETTE[i % len(PALETTE)] for i in range(len(zone_counts))],
               edgecolor="none")
ax.set_xlabel("Number of Pickups", fontsize=12)
ax.set_title("📍  Top Pickup Zones", fontsize=15, pad=14, fontweight="bold")
ax.grid(axis="x", alpha=0.3)
for bar, val in zip(bars, zone_counts.values):
    ax.text(val + 10, bar.get_y() + bar.get_height()/2,
            f"{val:,}", va="center", fontsize=9, color=TEXT_COLOR)
plt.tight_layout()
plt.savefig("outputs/04_top_zones.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅  Saved 04_top_zones.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART 5 – KMeans Clustering (find demand hotspots)
# ═══════════════════════════════════════════════════════════════════════════
coords = df[["pickup_lat", "pickup_lon"]].values
scaler = StandardScaler()
coords_scaled = scaler.fit_transform(coords)

# Elbow method
inertias = []
K_range = range(2, 12)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(coords_scaled)
    inertias.append(km.inertia_)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Elbow curve
axes[0].plot(list(K_range), inertias, color=ACCENT, linewidth=2.5,
             marker="o", markersize=6)
axes[0].axvline(x=8, color="#4ECDC4", linewidth=1.5, linestyle="--", label="Chosen K=8")
axes[0].set_xlabel("Number of Clusters (K)", fontsize=12)
axes[0].set_ylabel("Inertia", fontsize=12)
axes[0].set_title("Elbow Method – Optimal K", fontsize=13, fontweight="bold")
axes[0].legend(facecolor=BG_COLOR)
axes[0].grid(alpha=0.3)

# Scatter of clusters
K_BEST = 8
km_final = KMeans(n_clusters=K_BEST, random_state=42, n_init=10)
df["cluster"] = km_final.fit_predict(coords_scaled)
centers_scaled = km_final.cluster_centers_
centers = scaler.inverse_transform(centers_scaled)

for i in range(K_BEST):
    mask = df["cluster"] == i
    axes[1].scatter(df.loc[mask, "pickup_lon"], df.loc[mask, "pickup_lat"],
                    s=4, alpha=0.35, color=PALETTE[i % len(PALETTE)], label=f"Cluster {i+1}")

axes[1].scatter(centers[:, 1], centers[:, 0],
                s=180, c="white", edgecolors="black", zorder=5,
                marker="*", label="Centroids")
axes[1].set_xlabel("Longitude", fontsize=12)
axes[1].set_ylabel("Latitude", fontsize=12)
axes[1].set_title(f"KMeans Clustering  (K={K_BEST})", fontsize=13, fontweight="bold")
axes[1].legend(fontsize=7, ncol=2, facecolor=BG_COLOR, loc="lower right")
axes[1].grid(alpha=0.3)

fig.suptitle("🤖  Unsupervised Hotspot Detection (KMeans)", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/05_kmeans_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅  Saved 05_kmeans_clusters.png")


# ═══════════════════════════════════════════════════════════════════════════
# CHART 6 – Heatmap: Hour × Day demand matrix
# ═══════════════════════════════════════════════════════════════════════════
pivot = df.pivot_table(index="day_of_week", columns="hour",
                       values="fare_usd", aggfunc="count").reindex(day_order)

fig, ax = plt.subplots(figsize=(16, 5))
sns.heatmap(pivot, ax=ax, cmap="YlOrRd", linewidths=0.4, linecolor="#111",
            cbar_kws={"label": "Ride Count"}, annot=False)
ax.set_title("🔥  Ride Frequency Heatmap  (Day × Hour)", fontsize=15,
             pad=14, fontweight="bold")
ax.set_xlabel("Hour of Day", fontsize=12)
ax.set_ylabel("", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/06_heatmap_day_hour.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅  Saved 06_heatmap_day_hour.png")


# ═══════════════════════════════════════════════════════════════════════════
# MAP 1 – Interactive Folium Heatmap
# ═══════════════════════════════════════════════════════════════════════════
nyc_map = folium.Map(location=[40.73, -73.93], zoom_start=11,
                     tiles="CartoDB dark_matter")

heat_data = df[["pickup_lat", "pickup_lon"]].values.tolist()
HeatMap(heat_data, radius=12, blur=15, min_opacity=0.4,
        gradient={"0.2": "#4ECDC4", "0.5": "#FFD166", "0.8": "#FF6B6B",
                  "1.0": "#C77DFF"}).add_to(nyc_map)

# Add cluster centroids as markers
for i, (clat, clon) in enumerate(centers):
    cluster_size = int((df["cluster"] == i).sum())
    folium.CircleMarker(
        location=[clat, clon],
        radius=10 + cluster_size // 150,
        color="white",
        fill=True,
        fill_color=PALETTE[i % len(PALETTE)],
        fill_opacity=0.8,
        popup=folium.Popup(
            f"<b>Cluster {i+1}</b><br>Rides: {cluster_size:,}<br>"
            f"Lat: {clat:.4f}<br>Lon: {clon:.4f}",
            max_width=180
        ),
        tooltip=f"Cluster {i+1} — {cluster_size:,} rides"
    ).add_to(nyc_map)

nyc_map.save("outputs/interactive_map.html")
print("✅  Saved interactive_map.html")


# ═══════════════════════════════════════════════════════════════════════════
# Summary stats
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "═"*55)
print("  📊  PROJECT SUMMARY")
print("═"*55)
print(f"  Total rides        : {len(df):,}")
print(f"  Date range         : {df['timestamp'].min().date()} → {df['timestamp'].max().date()}")
print(f"  Avg fare           : ${df['fare_usd'].mean():.2f}")
print(f"  Peak hour          : {hourly.loc[hourly['rides'].idxmax(),'hour']:02d}:00")
print(f"  Busiest day        : {daily.loc[daily['rides'].idxmax(),'day_of_week']}")
print(f"  Top zone           : {zone_counts.index[0]}  ({zone_counts.iloc[0]:,} rides)")
print(f"  KMeans clusters    : {K_BEST}")
print("═"*55)
print("\n  Outputs saved in  →  outputs/")
print("  Open interactive_map.html in a browser for the live map!\n")

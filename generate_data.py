"""
generate_data.py
Generates synthetic NYC-style Uber ride data.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# --- NYC hotspot centers (lat, lon) with weights ---
HOTSPOTS = [
    (40.7580, -73.9855, 0.20),  # Times Square
    (40.7527, -73.9772, 0.15),  # Grand Central
    (40.7061, -74.0088, 0.12),  # Lower Manhattan / Wall St
    (40.7282, -73.7949, 0.10),  # JFK Airport
    (40.7769, -73.8740, 0.08),  # LaGuardia Airport
    (40.7484, -73.9967, 0.10),  # Chelsea / Penn Station
    (40.7831, -73.9712, 0.08),  # Upper West Side
    (40.7265, -73.9815, 0.07),  # East Village
    (40.6892, -73.9442, 0.05),  # Brooklyn / Williamsburg
    (40.7614, -73.9776, 0.05),  # Midtown East
]

def generate_rides(n=5000):
    rows = []
    for _ in range(n):
        # Pick a hotspot based on weights
        weights = [h[2] for h in HOTSPOTS]
        idx = np.random.choice(len(HOTSPOTS), p=np.array(weights)/sum(weights))
        lat_c, lon_c, _ = HOTSPOTS[idx]

        # Scatter around the hotspot
        lat = np.random.normal(lat_c, 0.012)
        lon = np.random.normal(lon_c, 0.015)

        # Random timestamp across 30 days
        day = np.random.randint(0, 30)
        # Hour weighted toward rush hours (8-9am, 5-7pm) and nightlife (10pm-2am)
        hour_probs = np.array([
            1, 0.5, 0.4, 0.3, 0.4, 0.7,   # 0–5
            1.2, 2.0, 3.5, 2.5, 2.0, 2.2, # 6–11
            2.5, 2.3, 2.0, 2.2, 2.8, 3.8, # 12–17
            3.5, 3.2, 2.8, 2.5, 2.2, 1.8  # 18–23
        ])
        hour_probs /= hour_probs.sum()
        hour = np.random.choice(24, p=hour_probs)
        minute = np.random.randint(0, 60)

        timestamp = pd.Timestamp("2024-01-01") + pd.Timedelta(days=day, hours=hour, minutes=minute)
        fare = round(np.random.uniform(5, 60) + hour * 0.3 + np.random.normal(0, 3), 2)
        fare = max(5, fare)

        rows.append({
            "pickup_lat": round(lat, 6),
            "pickup_lon": round(lon, 6),
            "timestamp": timestamp,
            "hour": hour,
            "day_of_week": timestamp.day_name(),
            "fare_usd": fare,
            "hotspot_name": [
                "Times Square", "Grand Central", "Lower Manhattan",
                "JFK Airport", "LaGuardia Airport", "Chelsea/Penn Station",
                "Upper West Side", "East Village", "Williamsburg",
                "Midtown East"
            ][idx]
        })

    df = pd.DataFrame(rows)
    df.to_csv("rides.csv", index=False)
    print(f"✅ Generated {len(df)} rides → rides.csv")
    return df

if __name__ == "__main__":
    generate_rides()

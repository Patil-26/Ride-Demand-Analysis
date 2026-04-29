# 🚗 Urban Ride Demand Analysis & Hotspot Detection

An end-to-end Data Science project that analyses and visualises urban ride demand patterns across New York City using synthetically generated ride-hailing data.

---

## 📌 Overview

This project simulates 5,000 Uber-style rides across NYC over 30 days and applies data science techniques to answer:
- **Where** are rides most frequently requested?
- **When** is demand at its peak?
- **Which zones** are natural demand hotspots?

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![Folium](https://img.shields.io/badge/Folium-Geospatial-green)
![Pandas](https://img.shields.io/badge/Pandas-Data-lightblue?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualisation-red)

| Library | Purpose |
|---|---|
| `scikit-learn` | KMeans Clustering, StandardScaler |
| `pandas` | Data handling and aggregation |
| `numpy` | Math operations and data generation |
| `matplotlib` | Static chart visualisations |
| `seaborn` | Frequency heatmap |
| `folium` | Interactive geospatial map |

---

## 🧠 ML Models Used

- **K-Means Clustering** — Unsupervised algorithm to detect geographic demand hotspots from pickup coordinates
- **Elbow Method** — Used to determine the optimal number of clusters (K=8)
- **StandardScaler** — Normalises lat/lon coordinates before clustering so distance calculations are unbiased

---

## 📊 Visualisations

| Chart | Description |
|---|---|
| Hourly Demand | Ride count across all 24 hours with peak hours highlighted |
| Daily Demand | Ride volume by day of the week |
| Fare Analysis | Fare distribution + average fare by hour |
| Top Pickup Zones | Ranked bar chart of the 10 busiest zones |
| KMeans Clusters | Elbow curve + scatter plot of 8 detected hotspots |
| Day × Hour Heatmap | Frequency matrix across all days and hours |
| Interactive Map | Folium HeatMap with clickable cluster centroids |

---

## 🗂️ Project Structure

```
Ride-Demand-Analysis/
│
├── generate_data.py       # Generates synthetic NYC ride dataset
├── analyse.py             # Full EDA + ML + visualisation pipeline
├── requirements.txt       # Dependencies
│
└── outputs/
    ├── rides.csv
    ├── 01_hourly_demand.png
    ├── 02_daily_demand.png
    ├── 03_fare_analysis.png
    ├── 04_top_zones.png
    ├── 05_kmeans_clusters.png
    ├── 06_heatmap_day_hour.png
    └── interactive_map.html
```

---

## 🚀 How to Run

**1. Clone the repo**
```bash
git clone https://github.com/Patil-26/Ride-Demand-Analysis.git
cd Ride-Demand-Analysis
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Generate the dataset**
```bash
python generate_data.py
```

**4. Run the analysis**
```bash
python analyse.py
```

**5. Open the interactive map**

Open `outputs/interactive_map.html` in any browser.

---

## 📈 Key Findings

- 🕔 **Peak demand** occurs at **17:00** on weekdays
- 📍 **Times Square** is the busiest zone with **21%** of all rides
- 💰 **Mean fare** across all rides is **$36.90**
- 🗺️ **8 distinct hotspot clusters** were detected using KMeans
- 📅 **Tuesday** is the busiest day of the week

---

## 📚 Concepts Covered

- Synthetic data generation with weighted probability distributions
- Exploratory Data Analysis (EDA)
- Unsupervised Machine Learning (KMeans)
- Feature preprocessing (StandardScaler)
- Geospatial visualisation (Folium)
- Temporal pattern analysis

---

## 👤 Author

**Atharva Patil**  
[GitHub](https://github.com/Patil-26)
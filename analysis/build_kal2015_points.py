"""Turn the compact Earth Engine export into the two CSVs described in the handover (04_data_format.md).

Input : data/kal2015_raw/part*.txt  (one line per point:
        key|lon|lat|prov|lc_raw_2014|lc digits 2010-2024|burn bits 2010-2024|dist_km)
        data/kal2015_raw/tile_areas.json  ({key: {"area_km2": .., "n": ..}})
Output: data/kal2015_burned_points.csv, data/kal2015_unburned_points.csv
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "kal2015_raw"
YEARS = list(range(2010, 2025))
PROV = {1: "Kalimantan Barat", 2: "Kalimantan Tengah", 3: "Kalimantan Selatan", 4: "Kalimantan Timur"}

rows = []
for f in sorted(RAW.glob("part*.txt")):
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        key, lon, lat, prov, raw, lcs, burns, dist = line.split("|")
        r = {"tile": key, "lon": float(lon), "lat": float(lat), "province": PROV.get(int(prov), "unknown"),
             "lc_raw_2014": int(raw)}
        r.update({f"lc_{y}": int(c) for y, c in zip(YEARS, lcs)})
        r.update({f"burn_{y}": int(c) for y, c in zip(YEARS, burns)})
        d = float(dist)
        r["dist_palm_2014_km"] = round(d, 2)
        rows.append(r)

df = pd.DataFrame(rows)
df["group"] = df["tile"].str[0].map({"B": "burned", "U": "unburned"})
df["dist_band_2014"] = pd.cut(df["dist_palm_2014_km"], [-0.01, 2, 5, 15, 1e9],
                              labels=["0-2", "2-5", "5-15", "15+"]).astype(str)

# weight = km2 each point represents (tile area of its group / points actually drawn in that tile)
areas = json.loads((RAW / "tile_areas.json").read_text())
n_drawn = df.groupby("tile").size()
df["weight_km2"] = df["tile"].map(lambda k: areas[k]["area_km2"] / n_drawn[k]).round(4)

cols = (["point_id", "group", "lon", "lat", "province", "lc_raw_2014"]
        + [f"lc_{y}" for y in YEARS] + [f"burn_{y}" for y in YEARS]
        + ["dist_palm_2014_km", "dist_band_2014", "weight_km2"])
for g, prefix in [("burned", "B"), ("unburned", "U")]:
    sub = df[df["group"] == g].reset_index(drop=True).copy()
    sub["point_id"] = [f"{prefix}{i:06d}" for i in range(len(sub))]
    sub[cols].to_csv(ROOT / "data" / f"kal2015_{g}_points.csv", index=False)
    print(g, len(sub))

# Sanity checks
b = df[df.group == "burned"]; u = df[df.group == "unburned"]
print("burn_2015 in burned group (should be 1.0):", b["burn_2015"].mean())
print("burn_2015 in unburned group (should be 0.0):", u["burn_2015"].mean())
print("Provinces:", df.province.value_counts().to_dict())
print("2014 class shares, burned:", (b.lc_2014.value_counts(normalize=True).sort_index() * 100).round(1).to_dict())
print("2014 class shares, unburned:", (u.lc_2014.value_counts(normalize=True).sort_index() * 100).round(1).to_dict())
print("Burned area implied by weights (km2):", round(b.weight_km2.sum()))

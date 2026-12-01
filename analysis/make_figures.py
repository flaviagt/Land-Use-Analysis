"""DSC 190 - Kalimantan 2015 fire case study: figures for the Dec 1 talk.

Usage
-----
    # mock data (for testing only - every number is FAKE)
    python make_figures.py MOCK_kal2015_points.csv

    # real data, once Flavia's export is ready
    python make_figures.py kal2015_burned_points.csv kal2015_unburned_points.csv

Optional:  --fig1 Fig1_data_burned_area_Mha.csv   (midterm burned-area-by-year table)
           --out figures/                         (output folder, default ./figures)

Outputs (PNG, 200 dpi, 16:9-friendly) + small CSVs with the numbers behind each figure:
    F1_why2015_where.png       why 2015 + where it burned
    F2_who_is_in_sample.png    burned vs unburned on the matching variables ("comparable")
    F3_landcover_paths.png     forest / scrub / oil palm every year 2010-2024 (core result, H2)
    F4_oilpalm_by_distance.png became oil palm by 2024, by distance to oil palm (H1)
    F5_reburning.png           burning again after 2015 (oral-exam "changes in between")
    F6_top_paths.png           most common year-by-year paths of burned land (backup / paper)
    check_2016_anomaly.txt     numbers for the 2016 question (backup)

Design choices (say these on the slides):
  * "Comparable" = same 2014 land cover (forest or scrub) x province x distance band to
    oil palm x fire history 2010-14. Unburned points are re-weighted so that, within each
    2014 land-cover group, their mix of province / distance / history matches the burned
    points exactly (exact matching on cells). Burned points in a cell with no unburned
    point are dropped and counted.
  * Map "flicker": a one-year blip (A > B > A) is set back to A before anything is counted.
  * "Became oil palm" = oil palm in two consecutive years (as in the midterm).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------- setup
YEARS = list(range(2010, 2025))
POST = list(range(2016, 2025))
LC = {1: "Forest", 2: "Scrub", 3: "Oil palm", 4: "Pulpwood", 5: "Other agriculture", 6: "Other"}
BANDS = ["0-2", "2-5", "5-15", "15+"]

# Colours: one fixed colour per land-cover class, one per group. Burned vs unburned is
# ALSO shown by line style (solid / dashed), so nothing relies on colour alone.
C_LC = {"Forest": "#008a17", "Scrub": "#f2a600", "Oil palm": "#6a4ce2",
        "Pulpwood": "#00b894", "Other agriculture": "#257de0", "Other": "#9c9c9c"}
C_BURNED, C_UNBURNED = "#f47230", "#666666"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

KAL_AREA_KM2 = 538_047        # Kalimantan (FAO GAUL), from the midterm
BURNED_2015_KM2 = 7_515       # 2015 burned area from midterm Fig 1 (0.7515 Mha); used only
                              # if weight_km2 is blank, to turn the oversample into area

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


# ----------------------------------------------------------------------------- data
def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    lc = df[[f"lc_{y}" for y in YEARS]].to_numpy()

    # Smooth one-year flicker: if the year before and the year after agree, use them.
    sm = lc.copy()
    for j in range(1, len(YEARS) - 1):
        blip = (lc[:, j - 1] == lc[:, j + 1]) & (lc[:, j] != lc[:, j - 1])
        sm[blip, j] = lc[blip, j - 1]
    for j, y in enumerate(YEARS):
        df[f"s_{y}"] = sm[:, j]          # smoothed land cover

    df["start"] = df["lc_2014"].map(LC)
    df["fires_before"] = df[[f"burn_{y}" for y in range(2010, 2015)]].sum(axis=1)
    df["history"] = np.where(df["fires_before"] == 0, "first-time", "burned before")
    df["reburns_after"] = df[[f"burn_{y}" for y in POST]].sum(axis=1)
    palm = df[[f"s_{y}" for y in YEARS]].eq(3).to_numpy()
    stable = palm[:, 1:] & palm[:, :-1]                     # palm in year t-1 and t
    post_cols = [YEARS.index(y) - 1 for y in POST]          # index into `stable`
    df["became_palm"] = stable[:, post_cols].any(axis=1) & (df["lc_2014"] != 3)
    return df


def add_match_weights(df):
    """Exact matching on cells: weight unburned points so each cell's unburned total
    equals its burned count. Returns df with column w (burned = 1) and a small report."""
    cell = ["lc_2014", "province", "dist_band_2014", "history"]
    nb = df[df.group == "burned"].groupby(cell).size().rename("nb")
    nu = df[df.group == "unburned"].groupby(cell).size().rename("nu")
    df = df.join(pd.concat([nb, nu], axis=1).fillna(0), on=cell)
    df["w"] = np.where(df.group == "burned", 1.0, df["nb"] / df["nu"].where(df["nu"] > 0))
    unmatched = (df.group == "burned") & (df["nu"] == 0)
    df.loc[unmatched, "w"] = np.nan                         # no comparison -> dropped
    df["w"] = df["w"].fillna(0)
    rep = (df[df.group == "burned"].assign(unmatched=unmatched)
           .groupby("start")["unmatched"].agg(["sum", "size"]))
    return df, rep


def wshare(d, mask_col_or_series, w="w"):
    """Weighted share (%) and a rough 95% half-width using Kish effective n."""
    x = mask_col_or_series.astype(float)
    ww = d[w]
    if ww.sum() == 0:
        return np.nan, np.nan, 0
    p = (x * ww).sum() / ww.sum()
    n_eff = ww.sum() ** 2 / (ww ** 2).sum()
    return 100 * p, 196 * np.sqrt(p * (1 - p) / n_eff), int((ww > 0).sum())


def stamp(fig, mock):
    if mock:
        fig.text(0.5, 0.5, "MOCK DATA - NOT REAL", fontsize=40, color="#ec4647",
                 alpha=0.18, ha="center", va="center", rotation=20, weight="bold")


def nat(df):
    """Forest and scrub in 2014 (the main focus), matched rows only."""
    return df[df["lc_2014"].isin([1, 2]) & (df["w"] > 0)]


# ----------------------------------------------------------------------------- F1
def fig1(df, fig1_csv, out, mock):
    """Why 2015 (biggest burn year) + where the sample points are."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    if fig1_csv and Path(fig1_csv).exists():
        t = pd.read_csv(fig1_csv).set_index("year")
        total = t.sum(axis=1)
        forest = t["Forest"]
        a.bar(t.index, total - forest, color="#c2c2c2", width=0.8, label="Was not forest the year before")
        a.bar(t.index, forest, bottom=total - forest, color=C_LC["Forest"], width=0.8,
              label="Was forest the year before")
        a.bar([2015], [total[2015]], fill=False, edgecolor=C_BURNED, linewidth=2.5, width=0.8)
        a.annotate("2015: largest burn\nin the record", (2015, total[2015]), (2016.6, total[2015] * 0.95),
                   color=INK, fontsize=10, arrowprops=dict(arrowstyle="-", color=INK2))
        a.annotate(f"2016: {100 * forest[2016] / total[2016]:.0f}% was forest\n(see backup slide)",
                   (2016, total[2016]), (2019.6, total[2016] + 0.11), color=INK, fontsize=10,
                   arrowprops=dict(arrowstyle="-", color=INK2))
        a.set_ylabel("Burned area (million ha)")
        a.set_title("Burned area in Kalimantan by year (MapBiomas Fire)", loc="left")
        a.legend(loc="upper left", fontsize=9)
        a.set_xlim(2000.3, 2024.7)
        a.grid(axis="x", visible=False)
    else:
        a.text(0.5, 0.5, "pass --fig1 Fig1_data_burned_area_Mha.csv", ha="center", transform=a.transAxes)

    u, bpts = df[df.group == "unburned"], df[df.group == "burned"]
    b.scatter(u.lon, u.lat, s=1.5, color="#c2c2c2", alpha=0.6, linewidths=0, label=f"Did not burn in 2015 (n={len(u):,})")
    b.scatter(bpts.lon, bpts.lat, s=2, color=C_BURNED, alpha=0.7, linewidths=0, label=f"Burned in 2015 (n={len(bpts):,})")
    b.set_aspect("equal")
    b.set_title("Where our sample points are", loc="left")
    b.set_xlabel("Longitude"); b.set_ylabel("Latitude")
    b.legend(loc="lower left", fontsize=9, markerscale=6)
    stamp(fig, mock)
    fig.savefig(out / "F1_why2015_where.png"); plt.close(fig)


# ----------------------------------------------------------------------------- F2
def fig2(df, out, mock):
    """Burned vs unburned on each matching variable: shows they differ -> why we match."""
    b, u = df[df.group == "burned"], df[df.group == "unburned"]
    vars_ = [("start", "Land cover in 2014", list(LC.values())),
             ("history", "Fire history 2010-14", ["first-time", "burned before"]),
             ("dist_band_2014", "Distance to oil palm in 2014 (km)", BANDS),
             ("province", "Province", sorted(df.province.unique()))]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6))
    rows = []
    for ax, (col, title, cats) in zip(axes, vars_):
        pb = b[col].value_counts(normalize=True).reindex(cats).fillna(0) * 100
        pu = u[col].value_counts(normalize=True).reindex(cats).fillna(0) * 100
        y = np.arange(len(cats))
        ax.barh(y - 0.2, pb, height=0.38, color=C_BURNED, label="Burned 2015")
        ax.barh(y + 0.2, pu, height=0.38, color=C_UNBURNED, label="Not burned 2015")
        ax.set_yticks(y, [c.replace("Kalimantan ", "Kal. ") for c in cats])
        ax.invert_yaxis(); ax.set_title(title, loc="left"); ax.set_xlabel("% of group")
        ax.grid(axis="y", visible=False)
        rows += [{"variable": col, "category": c, "burned_%": round(pb[c], 1), "unburned_%": round(pu[c], 1)} for c in cats]
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle(f"Burned land is not like average land - so we compare within matching cells "
                 f"(n burned = {len(b):,}, n unburned = {len(u):,})", x=0.01, ha="left",
                 fontsize=12, weight="bold", color=INK)
    fig.tight_layout()
    stamp(fig, mock)
    fig.savefig(out / "F2_who_is_in_sample.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F2_balance_table_raw.csv", index=False)


# ----------------------------------------------------------------------------- F3
def fig3(df, out, mock):
    """Core result: share forest / scrub / oil palm every year, burned vs matched unburned."""
    d = nat(df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    rows = []
    for ax, (code, name) in zip(axes, [(1, "Forest"), (2, "Scrub")]):
        sub = d[d.lc_2014 == code]
        ends = []
        for grp, ls in [("burned", "-"), ("unburned", "--")]:
            g = sub[sub.group == grp]
            for cls in [1, 2, 3]:
                ys = [wshare(g, g[f"s_{y}"] == cls)[0] for y in YEARS]
                ax.plot(YEARS, ys, ls, color=C_LC[LC[cls]], lw=2.2 if grp == "burned" else 1.8)
                if grp == "burned":
                    ends.append([ys[-1], LC[cls]])
                rows += [{"start_2014": name, "group": grp, "class": LC[cls], "year": y, "pct": round(v, 2)}
                         for y, v in zip(YEARS, ys)]
        ends.sort()                                     # nudge end labels apart
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 5)
        for yv, lab in ends:
            ax.text(2024.3, yv, lab, color=INK, va="center", fontsize=9)
        nb, nu = (sub.group == "burned").sum(), (sub.group == "unburned").sum()
        ax.axvspan(2014.5, 2015.5, color=C_BURNED, alpha=0.12, lw=0)
        ax.text(2015, 103, "2015 fire", ha="center", color=INK2, fontsize=9)
        ax.set_title(f"Land that was {name.lower()} in 2014   (burned n={nb:,}, unburned n={nu:,})", loc="left")
        ax.set_xlim(2009.5, 2026.3); ax.set_ylim(0, 108)
        ax.set_xticks([2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024])
    axes[0].set_ylabel("% of points (flicker-smoothed)")
    axes[0].plot([], [], "-", color=INK, label="Burned in 2015")
    axes[0].plot([], [], "--", color=INK, label="Not burned (matched)")
    axes[0].legend(loc="center left", fontsize=9)
    fig.tight_layout(); stamp(fig, mock)
    fig.savefig(out / "F3_landcover_paths.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F3_landcover_paths.csv", index=False)


# ----------------------------------------------------------------------------- F4
def fig4(df, out, mock):
    """H1: share that became (stable) oil palm by 2024, by distance band."""
    d = nat(df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    rows = []
    for ax, (code, name) in zip(axes, [(1, "Forest"), (2, "Scrub")]):
        x = np.arange(len(BANDS))
        for k, (grp, col) in enumerate([("burned", C_BURNED), ("unburned", C_UNBURNED)]):
            vals = []
            for band in BANDS:
                g = d[(d.lc_2014 == code) & (d.group == grp) & (d.dist_band_2014 == band)]
                p, ci, n = wshare(g, g["became_palm"])
                vals.append((p, ci, n))
                rows.append({"start_2014": name, "group": grp, "band": band, "pct": round(p, 2), "ci95": round(ci, 2), "n": n})
            off = -0.2 if k == 0 else 0.2
            ax.bar(x + off, [v[0] for v in vals], 0.38, yerr=[v[1] for v in vals], color=col,
                   error_kw=dict(ecolor=INK2, lw=1, capsize=2),
                   label="Burned in 2015" if k == 0 else "Not burned (matched)")
            for xi, (p, ci, n) in zip(x + off, vals):
                ax.text(xi, (0 if np.isnan(p) else p + ci) + 0.4, f"n={n}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(x, [f"{b} km" for b in BANDS]); ax.grid(axis="x", visible=False)
        ax.set_title(f"Was {name.lower()} in 2014", loc="left")
        ax.set_xlabel("Distance to nearest oil palm in 2014")
    axes[0].set_ylabel("% that became oil palm by 2024")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout(); stamp(fig, mock)
    fig.savefig(out / "F4_oilpalm_by_distance.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F4_oilpalm_by_distance.csv", index=False)


# ----------------------------------------------------------------------------- F5
def fig5(df, out, mock):
    """Re-burning: (a) % burning each year, burned vs matched unburned;
    (b) running total burned again after 2015, by fire history."""
    d = nat(df)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6))
    rows = []
    for grp, col, ls in [("burned", C_BURNED, "-"), ("unburned", C_UNBURNED, "--")]:
        g = d[d.group == grp]
        ys = [np.nan if y == 2015 else wshare(g, g[f"burn_{y}"] == 1)[0] for y in YEARS]
        a.plot(YEARS, ys, ls, marker="o", ms=4, color=col, lw=2,
               label="Burned in 2015" if grp == "burned" else "Not burned in 2015 (matched)")
        rows += [{"panel": "annual", "group": grp, "year": y, "pct": round(v, 2)} for y, v in zip(YEARS, ys)]
    a.axvspan(2014.5, 2015.5, color=C_BURNED, alpha=0.12, lw=0)
    a.text(2015, a.get_ylim()[1] * 0.95, "2015\n(by design)", ha="center", va="top", fontsize=8.5, color=INK2)
    a.set_title("% of points burning each year", loc="left"); a.set_ylabel("% burned that year")
    a.legend(loc="upper right", fontsize=9); a.set_xticks([2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024])

    series = [("burned", "first-time", C_BURNED, "-", "Burned 2015, first-time"),
              ("burned", "burned before", C_BURNED, ":", "Burned 2015, burned before 2015"),
              ("unburned", None, C_UNBURNED, "--", "Not burned 2015 (matched), any fire")]
    for grp, hist, col, ls, lab in series:
        g = d[d.group == grp] if hist is None else d[(d.group == grp) & (d.history == hist)]
        ys = []
        for y in POST:
            ever = g[[f"burn_{t}" for t in range(2016, y + 1)]].sum(axis=1) > 0
            ys.append(wshare(g, ever)[0])
        b.plot(POST, ys, ls, color=col, lw=2.2, marker="o", ms=4, label=f"{lab} (n={len(g):,})")
        rows += [{"panel": "cumulative", "group": lab, "year": y, "pct": round(v, 2)} for y, v in zip(POST, ys)]
    b.set_title("% burned again at least once since 2016 (running total)", loc="left")
    b.set_ylabel("% burned again"); b.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(); stamp(fig, mock)
    fig.savefig(out / "F5_reburning.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F5_reburning.csv", index=False)


# ----------------------------------------------------------------------------- F6
def short_path(r):
    """Compress a smoothed 2014-2024 path into runs, marking fires: e.g.
    'Forest > [fire] Scrub > Oil palm'. 2015 fire is the starting event."""
    out, prev = [LC[r["s_2014"]]], r["s_2014"]
    for y in range(2015, 2025):
        cur, fire = r[f"s_{y}"], (r[f"burn_{y}"] == 1)
        if fire and y != 2015 and (not out[-1].endswith("[fire]")):
            out.append("[fire]")
        if cur != prev:
            out.append(LC[cur]); prev = cur
    return " > ".join(out)


def fig6(df, out, mock, top=8):
    d = df[(df.group == "burned") & df.lc_2014.isin([1, 2])].copy()
    d["path"] = d.apply(short_path, axis=1)
    tabs = []
    for code, name in [(1, "Forest"), (2, "Scrub")]:
        s = d[d.lc_2014 == code]["path"].value_counts(normalize=True).mul(100).round(1)
        tabs.append((name, s.head(top), (d.lc_2014 == code).sum()))
        s.rename("pct").to_csv(out / f"F6_paths_{name.lower()}_2014.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.36 * top + 0.9))
    for ax, (name, s, n) in zip(axes, tabs):
        ax.axis("off")
        tb = ax.table(cellText=[[p, f"{v:.1f}%"] for p, v in s.items()],
                      colLabels=["Path 2014 > 2024 (2015 fire not shown)", "% of points"],
                      colWidths=[0.82, 0.18], loc="upper left", cellLoc="left")
        tb.auto_set_font_size(False); tb.set_fontsize(9.5); tb.scale(1, 1.45)
        for (r_, c_), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            if r_ == 0:
                cell.set_text_props(weight="bold", color=INK)
        ax.set_title(f"Burned in 2015, was {name.lower()} in 2014 (n={n:,}): most common paths",
                     loc="left", fontsize=11)
    stamp(fig, mock)
    fig.savefig(out / "F6_top_paths.png"); plt.close(fig)


# ----------------------------------------------------------------------------- 2016 check
def check_2016(df, out):
    """Backup numbers for the 2016 anomaly. Uses area weights to undo the oversampling."""
    d = df.copy()
    if "weight_km2" in d and d["weight_km2"].notna().all():
        d["aw"] = d["weight_km2"]
        note = "area weights from weight_km2"
    else:
        nb, nu = (d.group == "burned").sum(), (d.group == "unburned").sum()
        d["aw"] = np.where(d.group == "burned", BURNED_2015_KM2 / nb, (KAL_AREA_KM2 - BURNED_2015_KM2) / nu)
        note = f"approx. area weights (2015 burned = {BURNED_2015_KM2:,} km2 of {KAL_AREA_KM2:,} km2)"
    b16 = d[d.burn_2016 == 1]
    lines = [f"2016 anomaly check  [{note}]", f"sample points that burned in 2016: {len(b16):,} "
             f"(burned group {int((b16.group == 'burned').sum())}, unburned group {int((b16.group == 'unburned').sum())})"]
    if len(b16):
        tot = b16.aw.sum()
        lines.append(f"est. 2016 burned area: {tot:,.0f} km2")
        lines.append(f"share of 2016 burned area that ALSO burned in 2015: {100 * b16.loc[b16.burn_2015 == 1, 'aw'].sum() / tot:.1f}%")
        for y in (2014, 2015, 2016):
            sh = b16.groupby(b16[f"lc_{y}"].map(LC))["aw"].sum() / tot * 100
            lines.append(f"land cover in {y} of 2016-burned area (%): " + ", ".join(f"{k} {v:.0f}" for k, v in sh.sort_values(ascending=False).items()))
        # Are 2016 burns on 'unburned-in-2015' land next to 2015 burn scars?
        from scipy.spatial import cKDTree
        def xy(t):  # rough km coordinates near the equator
            return np.c_[t.lon.to_numpy() * 111.32 * np.cos(np.radians(t.lat.to_numpy())), t.lat.to_numpy() * 110.57]
        tree = cKDTree(xy(d[d.group == "burned"]))
        u = d[d.group == "unburned"]
        dist_all = tree.query(xy(u))[0]
        dist_16 = tree.query(xy(u[u.burn_2016 == 1]))[0] if (u.burn_2016 == 1).any() else np.array([np.nan])
        lines.append(f"median distance to nearest 2015-burned sample point: 2016-burned unburned-group points "
                     f"{np.nanmedian(dist_16):.1f} km vs all unburned-group points {np.median(dist_all):.1f} km")
    (out / "check_2016_anomaly.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--fig1", default="Fig1_data_burned_area_Mha.csv")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    mock = any("MOCK" in Path(p).name.upper() for p in args.csv)

    df = load(args.csv)
    df, rep = add_match_weights(df)
    print("Burned points with no unburned match in their cell (dropped from F3-F5):")
    print(rep.loc[rep.index.isin(["Forest", "Scrub"])].to_string(), "\n")

    fig1(df, args.fig1, out, mock)
    fig2(df, out, mock)
    fig3(df, out, mock)
    fig4(df, out, mock)
    fig5(df, out, mock)
    fig6(df, out, mock)
    check_2016(df, out)
    print(f"\nSaved figures to {out.resolve()}" + ("   ** MOCK DATA: numbers are fake **" if mock else ""))

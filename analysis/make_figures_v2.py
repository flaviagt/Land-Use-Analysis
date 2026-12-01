"""Revised figures (v2) for the Dec 1 talk. Reuses Irina's data loading and matching
(make_figures.py: load, add_match_weights, wshare, short_path) and changes the plots.

Run:
  python make_figures_v2.py kal2015_burned_points.csv kal2015_unburned_points.csv \
      --fullres kalimantan_burned_area_by_year_fullres.csv --grid burn_grid_005deg.json --out figures_v2

Conventions used in every figure
  * Orange = burned in 2015, grey = comparable (matched) land that did not burn in 2015.
    Groups are also told apart by line style or direct labels, never colour alone.
  * Land-cover colours: Forest green, Scrub ochre, Oil palm purple, Other grey.
  * Every % is a weighted share of sample points. Burned points weigh 1; each unburned point is
    weighted so that, within each cell (2014 land cover x province x distance band x fire history
    2010-14), the unburned total equals the burned count ("exact matching", target = burned land).
  * 95% intervals use the Kish effective sample size; they ignore spatial clustering, so they are
    somewhat too narrow.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from make_figures import load, add_match_weights, wshare, short_path, LC, YEARS, POST

ORANGE, GREY = "#d9541e", "#5f6b7a"
C = {"Forest": "#1b7f2e", "Scrub": "#b8860b", "Oil palm": "#6a4ce2", "Other": "#a3a3a3"}
INK, INK2, GRID = "#191919", "#5a5a5a", "#e7e7e7"
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def headline(fig, title, sub=None):
    fig._hl = (title, sub)


def layout(fig):
    h = fig.get_figheight()
    title, sub = getattr(fig, "_hl", ("", None))
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.80 / h])
    fig.text(0.01, 1 - 0.08 / h, title, ha="left", va="top", fontsize=13.5, weight="bold", color=INK)
    if sub:
        fig.text(0.01, 1 - 0.40 / h, sub, ha="left", va="top", fontsize=10, color=INK2)


def match(df):
    """Exact matching on cells: 2014 land cover x province x distance band x fire history 2010-14
    x peat swamp forest in 2014. Unburned points in each cell are weighted to sum to the burned count."""
    df = df.copy()
    df["peat"] = (df.lc_raw_2014 == 76).astype(int)
    cell = ["lc_2014", "province", "dist_band_2014", "history", "peat"]
    nb = df[df.group == "burned"].groupby(cell).size().rename("nb")
    nu = df[df.group == "unburned"].groupby(cell).size().rename("nu")
    df = df.join(pd.concat([nb, nu], axis=1).fillna(0), on=cell)
    df["w"] = np.where(df.group == "burned", 1.0, df.nb / df.nu.where(df.nu > 0))
    df.loc[(df.group == "burned") & (df.nu == 0), "w"] = np.nan
    df["w"] = df.w.fillna(0)
    return df


def nat(df):
    return df[df.lc_2014.isin([1, 2]) & (df.w > 0)]


# --------------------------------------------------------------------------- F1
def f1(fullres_csv, grid_json, out):
    t = pd.read_csv(fullres_csv).set_index("year")["burned_km2"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    cols = [ORANGE if y == 2015 else "#c9ccd1" for y in t.index]
    a.bar(t.index, t.values, color=cols, width=0.78)
    for y in [2015, 2014, 2019]:
        a.text(y, t[y] + 120, f"{t[y]:,}", ha="center", fontsize=8.5, color=INK if y == 2015 else INK2,
               weight="bold" if y == 2015 else "normal")
    a.set_ylabel("Burned area (km²)")
    a.set_title("Burned area in Kalimantan each year, 2000–2024")
    a.set_xlim(1999.4, 2024.6); a.grid(axis="x", visible=False); a.set_ylim(0, 8200)

    G = json.loads(Path(grid_json).read_text())
    kal = np.array(G["kal"]); res = G["res"]; ny, nx = kal.shape
    ext = [G["lon0"] - res / 2, G["lon0"] + (nx - .5) * res, G["lat0"] - (ny - .5) * res, G["lat0"] + res / 2]
    bm = np.where(kal > 0, np.clip(np.array(G["b2015"], float), 0, 1), np.nan)
    cmap = ListedColormap(["#eceee9", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"])
    norm = BoundaryNorm([0, .001, .02, .10, .25, 1.01], cmap.N)
    b.imshow(bm, extent=ext, cmap=cmap, norm=norm, interpolation="nearest")
    b.set_xlim(108.5, 119.1); b.set_ylim(-4.3, 4.4); b.set_aspect("equal")
    b.set_title("Where it burned in 2015 (share of each ≈5.5 km cell)")
    b.set_xlabel("Longitude (°E)"); b.set_ylabel("Latitude (°)")
    hs = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(5)]
    b.legend(hs, ["none", "<2%", "2–10%", "10–25%", ">25%"], loc="upper left", fontsize=8.5, title="burned",
             title_fontsize=8.5, ncol=1, bbox_to_anchor=(1.0, 1.0))
    headline(fig, "2015 had the largest burned area in Kalimantan since 2000, concentrated in the southern lowlands",
             "MapBiomas Fire, every 30 m pixel counted (no sampling). 2014 and 2019 were close behind.")
    layout(fig)
    fig.savefig(out / "F1_why2015_where.png"); plt.close(fig)


# --------------------------------------------------------------------------- F2
def f2(df, out):
    d = df[df.lc_2014.isin([1, 2])]
    b, u = d[d.group == "burned"], d[d.group == "unburned"]
    um = u[u.w > 0]
    def three(fn):
        return 100 * fn(b).mean(), 100 * fn(u).mean(), 100 * np.average(fn(um), weights=um.w)
    items = [("Used in matching", None)]
    items += [("Forest in 2014", lambda t: t.lc_2014 == 1), ("Scrub in 2014", lambda t: t.lc_2014 == 2),
              ("Burned at least once, 2010–14", lambda t: t.history == "burned before")]
    items += [(f"{k} km from oil palm (2014)", (lambda k: lambda t: t.dist_band_2014 == k)(k)) for k in ["0-2", "2-5", "5-15", "15+"]]
    items += [(p.replace("Kalimantan ", "") + " province", (lambda p: lambda t: t.province == p)(p)) for p in sorted(d.province.unique())]
    items += [("Peat swamp forest in 2014", lambda t: t.lc_raw_2014 == 76)]
    items += [("Not used in matching (check)", None),
              ("Forest in 2010", lambda t: t.lc_2010 == 1),
              ("Scrub in 2010", lambda t: t.lc_2010 == 2),
              ("Burned in 2014", lambda t: t.burn_2014 == 1)]
    rows, ypos, y = [], [], 0
    for lab, fn in items:
        if fn is None:
            y -= 0.6 if rows else 0
            rows.append(dict(label=lab, header=True)); ypos.append(y); y -= 1.0
        else:
            fb, fu, fm = three(fn)
            rows.append(dict(label=lab, header=False, burned=fb, unburned_raw=fu, unburned_matched=fm)); ypos.append(y); y -= 1.0
    T = pd.DataFrame(rows); T["y"] = ypos
    T[~T.header].drop(columns="header").round(1).to_csv(out / "F2_balance.csv", index=False)
    D = T[~T.header]

    fig, ax = plt.subplots(figsize=(10.5, 7.0))
    for _, r in D.iterrows():
        ax.plot([r.unburned_raw, r.burned], [r.y, r.y], color="#d5d8dc", lw=2, zorder=1)
    ax.scatter(D.unburned_raw, D.y, s=60, facecolor="white", edgecolor=GREY, lw=1.8, zorder=3, label="Not burned, before matching")
    ax.scatter(D.burned, D.y, s=70, color=ORANGE, zorder=4, label="Burned in 2015")
    ax.scatter(D.unburned_matched, D.y, s=26, marker="D", color=GREY, zorder=5, label="Not burned, after matching")
    ax.set_yticks(T.y, T.label)
    for tl, hdr in zip(ax.get_yticklabels(), T.header):
        if hdr:
            tl.set_weight("bold"); tl.set_color(INK)
    for yv in T[T.header].y:
        ax.axhline(yv - 0.5, color="#c2c2c2", lw=0.6)
    ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("% of points (land that was forest or scrub in 2014)")
    ax.set_xlim(-2, 100); ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=3, fontsize=9.5)
    headline(fig, "Burned land differed from typical land, so we compare it with matched land",
             "Matching makes the comparison group identical on the matched variables (diamonds sit on the orange dots).\n"
             "Variables NOT matched on show how close the groups really are.")
    layout(fig)
    fig.savefig(out / "F2_comparable.png"); plt.close(fig)


# --------------------------------------------------------------------------- F3
def series(g, cls):
    vals = [wshare(g, g[f"s_{y}"] == cls) for y in YEARS]
    return np.array([v[0] for v in vals]), np.array([v[1] for v in vals])


def f3(df, out):
    d = nat(df)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), sharex=True)
    rows = []
    for i, (code, start) in enumerate([(1, "forest"), (2, "scrub")]):
        sub = d[d.lc_2014 == code]
        nb, nu = (sub.group == "burned").sum(), (sub.group == "unburned").sum()
        for j, (cls, outc) in enumerate([(1, "Forest"), (2, "Scrub"), (3, "Oil palm")]):
            ax = axes[i, j]
            top = 0
            for grp, col, ls in [("unburned", GREY, "--"), ("burned", ORANGE, "-")]:
                g = sub[sub.group == grp]
                m, h = series(g, cls)
                ax.fill_between(YEARS, m - h, m + h, color=col, alpha=0.15, lw=0)
                ax.plot(YEARS, m, ls, color=col, lw=2.3)
                ax.text(2024.4, m[-1], f"{m[-1]:.0f}%", color=col, va="center", fontsize=9.5, weight="bold")
                top = max(top, np.nanmax(m + h))
                rows += [dict(start_2014=start, outcome=outc, group=grp, year=y, pct=round(v, 2), ci95=round(e, 2))
                         for y, v, e in zip(YEARS, m, h)]
            ax.axvspan(2014.5, 2015.5, color=ORANGE, alpha=0.10, lw=0)
            ax.set_ylim(0, 105 if top > 50 else max(10, np.ceil(top * 1.25 / 5) * 5))
            ax.set_xlim(2009.6, 2025.6); ax.set_xticks([2010, 2014, 2018, 2022])
            if i == 0:
                ax.set_title(f"% {outc.lower()}", color=C[outc])
            if j == 0:
                ax.set_ylabel(f"Was {start} in 2014\n(burned n={nb:,}; matched n={nu:,})", fontsize=10)
    hs = [plt.Line2D([], [], color=ORANGE, lw=2.3), plt.Line2D([], [], color=GREY, lw=2.3, ls="--")]
    fig.legend(hs, ["Burned in 2015", "Matched, not burned in 2015"], loc="upper right", ncol=2, fontsize=10,
               bbox_to_anchor=(0.995, 1 - 0.36 / fig.get_figheight()))
    headline(fig, "After the 2015 fire, burned forest mostly became scrub, while most matched unburned forest stayed forest",
             "% of points in each land cover, every year. Shaded = 95% interval; orange band = 2015 fire year. Y-axes differ by panel.")
    layout(fig)
    fig.savefig(out / "F3_backup_detail_all_classes.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F3_landcover_every_year.csv", index=False)


# --------------------------------------------------------------------------- F3 simple (one message each)
def f3a(df, out):
    """One message: how much burned forest was still forest, year by year."""
    d = nat(df); sub = d[d.lc_2014 == 1]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ends = {}
    for grp, col, ls, lab in [("unburned", GREY, "--", "Comparable forest that did not burn"),
                              ("burned", ORANGE, "-", "Forest that burned in 2015")]:
        g = sub[sub.group == grp]
        m, h = series(g, 1)
        ax.fill_between(YEARS, m - h, m + h, color=col, alpha=0.15, lw=0)
        ax.plot(YEARS, m, ls, color=col, lw=3)
        ax.text(2024.3, m[-1], f"{m[-1]:.0f}%  {lab}", color=col, va="center", fontsize=11, weight="bold")
        ends[grp] = m
    i16 = YEARS.index(2016)
    ax.annotate(f"{ends['burned'][i16]:.0f}% still forest\none year after the fire", (2016, ends["burned"][i16]),
                (2017.2, 52), fontsize=10, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.axvspan(2014.5, 2015.5, color=ORANGE, alpha=0.12, lw=0)
    ax.text(2015, 103, "2015 fire", ha="center", fontsize=9.5, color=INK2)
    ax.set_xlim(2009.6, 2031); ax.set_ylim(0, 108)
    ax.set_xticks([2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024])
    ax.set_ylabel("% of land that is forest")
    nb, nu = (sub.group == "burned").sum(), (sub.group == "unburned").sum()
    headline(fig, "Burned forest lost most of its forest cover within two years, and little has come back",
             f"Land that was forest in 2014 (burned n = {nb:,}; comparable unburned n = {nu:,}). Shaded = 95% interval.")
    layout(fig)
    fig.savefig(out / "F3_forest_remaining.png"); plt.close(fig)


def f3b(df, out):
    """One message: what the land was in 2024, burned vs comparable, for forest and scrub."""
    d = nat(df)
    groups = [(1, "burned", "Forest, burned in 2015"), (1, "unburned", "Forest, did not burn"),
              (2, "burned", "Scrub, burned in 2015"), (2, "unburned", "Scrub, did not burn")]
    cls = [("Forest", lambda t: t.s_2024 == 1), ("Scrub", lambda t: t.s_2024 == 2),
           ("Oil palm", lambda t: t.s_2024 == 3), ("Other", lambda t: ~t.s_2024.isin([1, 2, 3]))]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ypos = [3.3, 2.3, 1.0, 0.0]
    rows = []
    for yv, (code, grp, lab) in zip(ypos, groups):
        g = d[(d.lc_2014 == code) & (d.group == grp)]
        left = 0
        for cname, fn in cls:
            v = wshare(g, fn(g))[0]
            ax.barh(yv, v, left=left, height=0.72, color=C[cname], edgecolor="white", lw=1.5)
            if v >= 4:
                ax.text(left + v / 2, yv, f"{v:.0f}%", ha="center", va="center", fontsize=10.5,
                        color="white" if cname != "Other" else INK, weight="bold")
            rows.append(dict(group=lab, land_cover_2024=cname, pct=round(v, 1)))
            left += v
    ax.set_yticks(ypos, [g[2] for g in groups], fontsize=11)
    for yv, (_, grp, _) in zip(ypos, groups):
        ax.get_yticklabels()[ypos.index(yv)].set_color(ORANGE if grp == "burned" else GREY)
    ax.set_xlim(0, 100); ax.set_xlabel("% of land in 2024"); ax.grid(False)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    hs = [plt.Rectangle((0, 0), 1, 1, color=C[c]) for c, _ in cls]
    ax.legend(hs, [c for c, _ in cls], ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=10)
    headline(fig, "By 2024, burned forest was mostly scrub; burned scrub stayed scrub",
             "What the land was in 2024, by what it was in 2014 and whether it burned in 2015 (comparable unburned land is matched).")
    layout(fig)
    fig.savefig(out / "F3b_landcover_2024.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F3b_landcover_2024.csv", index=False)


# --------------------------------------------------------------------------- F4
def f4(df, out):
    d = nat(df).copy()
    d["band3"] = d.dist_band_2014.replace({"5-15": "5+", "15+": "5+"})
    bands = ["0-2", "2-5", "5+"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    rows = []
    for ax, (code, name) in zip(axes, [(1, "forest"), (2, "scrub")]):
        x = np.arange(3)
        nlab = []
        for k, (grp, col) in enumerate([("burned", ORANGE), ("unburned", GREY)]):
            vals = []
            for band in bands:
                g = d[(d.lc_2014 == code) & (d.group == grp) & (d.band3 == band)]
                p, ci, n = wshare(g, g.became_palm)
                vals.append((p, ci, n))
                rows.append(dict(start_2014=name, group=grp, band=band, pct=round(p, 1), ci95=round(ci, 1), n=n))
            off = -0.2 if k == 0 else 0.2
            ax.bar(x + off, [v[0] for v in vals], 0.38, color=col, yerr=[v[1] for v in vals],
                   error_kw=dict(ecolor=INK, lw=1, capsize=3),
                   label="Burned in 2015" if k == 0 else "Matched, not burned")
            for xi, (p, ci, n) in zip(x + off, vals):
                ax.text(xi, p + ci + 0.8, f"{p:.0f}%", ha="center", fontsize=9.5, color=INK, weight="bold")
            nlab.append([v[2] for v in vals])
        ax.set_xticks(x, [f"{b} km\n(n = {nb:,} / {nu:,})" for b, nb, nu in zip(bands, nlab[0], nlab[1])], fontsize=9.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Was {name} in 2014")
        ax.set_xlabel("Distance to the nearest oil palm in 2014  (n = burned / matched)")
    axes[0].set_ylabel("% that became oil palm by 2024")
    axes[0].legend(loc="upper right", fontsize=9.5)
    axes[0].set_ylim(0, 46)
    r = pd.DataFrame(rows).set_index(["start_2014", "group", "band"]).pct
    fb, fu = r[("forest", "burned", "0-2")], r[("forest", "unburned", "0-2")]
    sb, su = r[("scrub", "burned", "0-2")], r[("scrub", "unburned", "0-2")]
    headline(fig, f"Within 2 km of plantations, burned forest became oil palm more often ({fb:.0f}% vs {fu:.0f}%); burned scrub less often ({sb:.0f}% vs {su:.0f}%)",
             "Oil palm = mapped as oil palm two years in a row, 2016–2024. Bars: 95% intervals.")
    layout(fig)
    fig.savefig(out / "F4_oilpalm_by_distance.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F4_oilpalm_by_distance.csv", index=False)


# --------------------------------------------------------------------------- F5
def f5(df, out):
    d = nat(df)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    rows = []
    for grp, col, ls, lab in [("unburned", GREY, "--", "Matched, not burned in 2015"), ("burned", ORANGE, "-", "Burned in 2015")]:
        g = d[d.group == grp]
        ys = [np.nan if y == 2015 else wshare(g, g[f"burn_{y}"] == 1)[0] for y in YEARS]
        a.plot(YEARS, ys, ls, marker="o", ms=4, color=col, lw=2, label=lab)
        rows += [dict(panel="annual", group=grp, year=y, pct=None if np.isnan(v) else round(v, 2)) for y, v in zip(YEARS, ys)]
    a.axvspan(2009.5, 2014.5, color="#f1f2f4", lw=0, zorder=0)
    a.text(2012, 21.5, "before: similar by design\n(matched on fire history)", ha="center", fontsize=8.5, color=INK2, va="top")
    for y, lab in [(2019, "2019"), (2023, "2023")]:
        a.text(y, 23.2, f"{lab}\nEl Niño", ha="center", fontsize=8, color=INK2, va="top")
    a.set_ylim(0, 24); a.set_xticks([2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024])
    a.set_ylabel("% of points burned that year"); a.set_title("Burning each year")
    a.legend(loc="upper left", bbox_to_anchor=(0.0, 0.8), fontsize=9)

    for grp, hist, col, ls, lab in [("burned", "burned before", ORANGE, ":", "Burned 2015, had burned before"),
                                    ("burned", "first-time", ORANGE, "-", "Burned 2015, first fire"),
                                    ("unburned", "burned before", GREY, ":", "Not burned, had burned before"),
                                    ("unburned", "first-time", GREY, "--", "Not burned, no earlier fire")]:
        g = d[(d.group == grp) & (d.history == hist)]
        ys = [wshare(g, g[[f"burn_{t}" for t in range(2016, y + 1)]].sum(axis=1) > 0)[0] for y in POST]
        b.plot(POST, ys, ls, color=col, lw=2.3)
        b.text(2024.25, ys[-1], f"{ys[-1]:.0f}%  {lab}", va="center", fontsize=8.8, color=col)
        rows += [dict(panel="cumulative", group=lab, year=y, pct=round(v, 2)) for y, v in zip(POST, ys)]
    b.set_xlim(2015.6, 2029.5); b.set_xticks([2016, 2018, 2020, 2022, 2024]); b.set_ylim(0, 62)
    b.set_ylabel("% burned again at least once"); b.set_title("Running total of burning after 2015")
    ev = lambda g: wshare(g, g[[f"burn_{t}" for t in POST]].sum(axis=1) > 0)[0]
    pb, pu = ev(d[d.group == "burned"]), ev(d[d.group == "unburned"])
    a.annotate("2016: fire spread\nfrom 2015 scars", (2016, 16.6), (2016.6, 13.5), fontsize=8, color=INK2,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    headline(fig, f"Burned land kept burning: {pb:.0f}% burned again by 2024, vs {pu:.0f}% of comparable land",
             "Forest and scrub in 2014, matched comparison. Repeat fires cluster in El Niño drought years.")
    layout(fig)
    fig.savefig(out / "F5_reburning.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F5_reburning.csv", index=False)


# --------------------------------------------------------------------------- F6 alluvial
def collapse(code):
    return {1: "Forest", 2: "Scrub", 3: "Oil palm"}.get(code, "Other")


def alluvial(ax, d, years, title):
    order = ["Forest", "Scrub", "Oil palm", "Other"]
    states = {y: d[f"s_{y}"].map(collapse) for y in years}
    w = d.w.to_numpy(); W = w.sum()
    gap, xw = 0.02, 0.06
    pos = {}
    for k, y in enumerate(years):
        shares = {s: w[(states[y] == s).to_numpy()].sum() / W for s in order}
        top = 1 + gap * (len(order) - 1)
        for s in order:
            pos[(y, s)] = [top - shares[s], top]   # [bottom, top]
            top -= shares[s] + gap
        for s in order:
            b0, t0 = pos[(y, s)]
            if t0 - b0 > 0:
                ax.add_patch(plt.Rectangle((k - xw / 2, b0), xw, t0 - b0, color=C[s], lw=0, zorder=3))
                if t0 - b0 > 0.035:
                    lab = f"{s} {100 * (t0 - b0):.0f}%" if k in (0, len(years) - 1) else f"{100 * (t0 - b0):.0f}%"
                    ax.text(k + (xw if k == len(years) - 1 else -xw) * (1 if k == len(years) - 1 else 1) * (0.9 if k == len(years) - 1 else -0.9) if False else (k + 0.05 if k == len(years) - 1 else k - 0.05),
                            (b0 + t0) / 2, lab, ha="left" if k == len(years) - 1 else "right", va="center", fontsize=8.5, color=INK)
    for k in range(len(years) - 1):
        y0, y1 = years[k], years[k + 1]
        out_off = {s: pos[(y0, s)][1] for s in order}
        in_off = {s: pos[(y1, s)][1] for s in order}
        for s0 in order:
            for s1 in order:
                f = w[((states[y0] == s0) & (states[y1] == s1)).to_numpy()].sum() / W
                if f <= 0:
                    continue
                a_t, a_b = out_off[s0], out_off[s0] - f
                b_t, b_b = in_off[s1], in_off[s1] - f
                out_off[s0] -= f; in_off[s1] -= f
                xs = np.linspace(k + xw / 2, k + 1 - xw / 2, 40)
                sgm = 1 / (1 + np.exp(-((xs - xs[0]) / (xs[-1] - xs[0]) * 12 - 6)))
                ax.fill_between(xs, a_b + (b_b - a_b) * sgm, a_t + (b_t - a_t) * sgm, color=C[s0], alpha=0.35, lw=0)
    ax.set_xlim(-0.75, len(years) - 0.25); ax.set_ylim(-0.02, 1 + gap * 3 + 0.02)
    ax.set_xticks(range(len(years)), [str(y) for y in years]); ax.set_yticks([])
    ax.grid(False); ax.spines["left"].set_visible(False)
    ax.set_title(title)


def f6(df, out):
    d = nat(df)
    years = [2014, 2016, 2019, 2024]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    f = d[d.lc_2014 == 1]
    alluvial(axes[0], f[f.group == "burned"], years, f"Forest in 2014 that burned in 2015 (n={int((f.group == 'burned').sum()):,})")
    alluvial(axes[1], f[f.group == "unburned"], years, "Matched forest that did not burn in 2015 (weighted)")
    headline(fig, "Where burned forest went: most of it turned to scrub within two years, and some later to oil palm",
             "Flows between land-cover classes for the same points in 2014, 2016, 2019 and 2024 (flicker-smoothed)")
    layout(fig)
    fig.savefig(out / "F6_backup_alluvial.png"); plt.close(fig)

    # backup: cleaned top-path table (burned forest and scrub)
    db = d[d.group == "burned"].copy()
    db["path"] = db.apply(short_path, axis=1).str.replace("[fire]", "🔥 burned again", regex=False)
    with open(out / "F6b_top_paths.txt", "w") as fh:
        for code, name in [(1, "Forest"), (2, "Scrub")]:
            s = db[db.lc_2014 == code].path.value_counts(normalize=True).mul(100).round(1).head(8)
            fh.write(f"Burned in 2015, {name.lower()} in 2014: most common paths 2014-2024 (2015 fire itself not shown)\n")
            fh.write(s.to_string() + "\n\n")


def f6s(df, out):
    """One message: what burned forest turned into, every two years."""
    d = nat(df); g = d[(d.lc_2014 == 1) & (d.group == "burned")]
    yrs = [2014, 2016, 2018, 2020, 2022, 2024]
    cls = [("Forest", [1]), ("Scrub", [2]), ("Oil palm", [3]), ("Other", [4, 5, 6])]
    fig, ax = plt.subplots(figsize=(10, 5.0))
    rows = []
    for x, y in enumerate(yrs):
        bottom = 0
        for name, codes in cls:
            v = 100 * g[f"s_{y}"].isin(codes).mean()
            ax.bar(x, v, bottom=bottom, width=0.62, color=C[name], edgecolor="white", lw=1.5)
            if v >= 5:
                ax.text(x, bottom + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=10.5,
                        color="white" if name != "Other" else INK, weight="bold")
            rows.append(dict(year=y, land_cover=name, pct=round(v, 1)))
            bottom += v
    ax.set_xticks(range(len(yrs)), [f"{y}\n(before fire)" if y == 2014 else str(y) for y in yrs], fontsize=11)
    ax.set_ylim(0, 100); ax.set_ylabel("% of the burned forest"); ax.grid(False)
    for name, _ in cls[::-1]:
        pass
    hs = [plt.Rectangle((0, 0), 1, 1, color=C[c]) for c, _ in cls]
    ax.legend(hs, [c for c, _ in cls], ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=10.5)
    headline(fig, "What burned forest turned into: mostly scrub within two years, then slowly some oil palm",
             f"The same {len(g):,} forest points that burned in 2015, followed every two years.")
    layout(fig)
    fig.savefig(out / "F6_burned_forest_over_time.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F6_burned_forest_over_time.csv", index=False)


def f3_split(df, out):
    """Of the land that was forest in 2014: how many points out of 100 are still forest each year,
    split by whether the burned forest burned again after 2015."""
    d = nat(df); sub = d[d.lc_2014 == 1]
    b = sub[sub.group == "burned"]
    again = b[[f"burn_{y}" for y in POST]].sum(axis=1) > 0
    groups = [("Did not burn in 2015 (comparable forest)", sub[sub.group == "unburned"], GREY, "--"),
              ("Burned in 2015 only, never again", b[~again], ORANGE, "-"),
              ("Burned in 2015 and again later", b[again], "#8c2d04", ":")]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    rows = []
    for lab, g, col, ls in groups:
        m, h = series(g, 1)
        n = len(g) if g.group.iloc[0] == "burned" else None
        ax.fill_between(YEARS, m - h, m + h, color=col, alpha=0.13, lw=0)
        ax.plot(YEARS, m, ls, color=col, lw=3)
        cnt = f"  ({round(m[-1] / 100 * n):,} of {n:,} points)" if n else ""
        ax.text(2024.3, m[-1], f"{m[-1]:.0f}%  {lab}{cnt}", color=col, va="center", fontsize=10, weight="bold")
        rows += [dict(group=lab, year=y, pct_still_forest=round(v, 1)) for y, v in zip(YEARS, m)]
    ax.axvspan(2014.5, 2015.5, color=ORANGE, alpha=0.12, lw=0)
    ax.text(2015, 103, "2015 fire", ha="center", fontsize=9.5, color=INK2)
    ax.text(2012, 72, "Before the fire, all three\ngroups were ~98% forest", ha="center", fontsize=9.5, color=INK2)
    ax.set_xlim(2009.6, 2033.5); ax.set_ylim(0, 108)
    ax.set_xticks([2010, 2012, 2014, 2016, 2018, 2020, 2022, 2024])
    ax.set_ylabel("Still forest (% of points in the group)")
    headline(fig, "Forest that burned lost most of its forest cover, and burning again made it worse",
             "All land that was forest in 2014. Each line = % of that group's points mapped as forest that year "
             "(e.g. 26% = 26 of every 100 points).")
    layout(fig)
    fig.savefig(out / "F3_forest_remaining_split.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F3_forest_remaining_split.csv", index=False)


def f3b_v2(df, out):
    """Two panels (forest in 2014, scrub in 2014). Each bar = 100% of that group; colours = what it was in 2024."""
    d = nat(df)
    cls = [("Forest", [1]), ("Scrub", [2]), ("Oil palm", [3]), ("Other", [4, 5, 6])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), sharey=True)
    rows = []
    for ax, (code, start) in zip(axes, [(1, "forest"), (2, "scrub")]):
        for x, (grp, lab) in enumerate([("burned", "Burned\nin 2015"), ("unburned", "Did not burn\n(comparable)")]):
            g = d[(d.lc_2014 == code) & (d.group == grp)]
            bottom = 0
            for name, codes in cls:
                v = wshare(g, g.s_2024.isin(codes))[0]
                ax.bar(x, v, bottom=bottom, width=0.6, color=C[name], edgecolor="white", lw=1.5)
                if v >= 5:
                    ax.text(x, bottom + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=11,
                            color="white" if name != "Other" else INK, weight="bold")
                elif v >= 1.5:
                    ax.text(x + 0.32, bottom + v / 2, f"{v:.0f}% {name.lower()}", ha="left", va="center",
                            fontsize=9.5, color=C[name] if name != "Other" else INK2, weight="bold")
                rows.append(dict(start_2014=start, group=grp, land_cover_2024=name, pct=round(v, 1)))
                bottom += v
            ns = ns if x else []
            ns.append(len(g))
        ax.set_xticks([0, 1], [f"Burned in 2015\n(n = {ns[0]:,})", f"Did not burn, comparable\n(n = {ns[1]:,})"], fontsize=10.5)
        ax.set_title(f"Land that was {start} in 2014", fontsize=12)
        ax.set_ylim(0, 100); ax.grid(False); ax.set_xlim(-0.6, 1.6)
    axes[0].set_ylabel("% of the group's points in 2024")
    hs = [plt.Rectangle((0, 0), 1, 1, color=C[c]) for c, _ in cls]
    fig.legend(hs, [c for c, _ in cls], ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.04), fontsize=10.5)
    headline(fig, "Ten years on: burned forest was mostly scrub, while burned scrub simply stayed scrub",
             "Each bar = all points in that group (100%). Colours show what that land was in 2024.\n"
             "Read: of the forest that burned in 2015, 55 in every 100 points were scrub by 2024.")
    layout(fig)
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(out / "F3b_landcover_2024.png"); plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "F3b_landcover_2024.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--fullres", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", default="figures_v2")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    df = match(load(a.csv))
    f1(a.fullres, a.grid, out); f2(df, out); f3(df, out); f3a(df, out); f3_split(df, out); f3b_v2(df, out); f4(df, out); f5(df, out); f6(df, out); f6s(df, out)
    print("saved to", out.resolve())

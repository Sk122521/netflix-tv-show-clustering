"""Recreate the figures used in README.md.

Run from the repository root, with netflix_titles.csv in that folder:
    python src/make_figures.py
The pipeline is the same as in Netflix-style-intelligence-learning--Clustering.ipynb (same columns, seeds and k).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import dendrogram, linkage, set_link_color_palette
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.preprocessing import StandardScaler

SEED, K = 42, 4
FEATURES = ["seasons", "release_year", "maturity", "n_genres", "n_countries"]
LEVEL = {"TV-Y": 0, "TV-Y7": 0, "TV-Y7-FV": 0, "G": 0, "TV-G": 0,
         "PG": 1, "TV-PG": 1, "PG-13": 2, "TV-14": 2,
         "R": 3, "TV-MA": 3, "NC-17": 3, "UR": 3, "NR": 3}
NAMES = ["0 · Recent teen/adult, 1 season", "1 · Kids & family",
         "2 · Long-running series", "3 · International co-productions"]

# chart style: white surface, dark ink, grey secondary ink, hairline grid
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
})
OUT = Path("images")
OUT.mkdir(exist_ok=True)


def by_size(labels):
    order = pd.Series(labels).value_counts().index
    return pd.Series(labels).map({old: new for new, old in enumerate(order)}).values


# ---------------------------------------------------------------- data
raw = pd.read_csv("netflix_titles.csv")
shows = raw[raw["type"] == "TV Show"].reset_index(drop=True)
shows["seasons"] = shows["duration"].str.extract(r"(\d+)")[0].astype(float)
shows["maturity"] = shows["rating"].map(LEVEL)
shows = shows.dropna(subset=["maturity"]).reset_index(drop=True)
shows["n_genres"] = shows["listed_in"].str.count(",") + 1
shows["n_countries"] = (shows["country"].str.count(",") + 1).fillna(1)
X = StandardScaler().fit_transform(shows[FEATURES])

shows["kmeans"] = by_size(KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(X))
shows["ward"] = by_size(AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(X))
shows["kids_tag"] = shows["listed_in"].str.contains("Kids' TV", regex=False)

# ---------------------------------------------------------------- 1. elbow
ks = list(range(1, 9))
inertia = [KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X).inertia_ for k in ks]
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.plot(ks, inertia, color=BLUE, linewidth=2, marker="o", markersize=7,
        markeredgecolor="white", markeredgewidth=2)
ax.plot([K], [inertia[K - 1]], marker="o", markersize=11, color=BLUE,
        markeredgecolor="white", markeredgewidth=2)
ax.annotate(f"chosen k = {K}\n(gains start to slow)", (K, inertia[K - 1]),
            xytext=(K + 0.5, inertia[K - 1] + 1500), color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, linewidth=1))
ax.set_xticks(ks)
ax.set_xlabel("number of groups (k)")
ax.set_ylabel("inertia (lower = tighter groups)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_title("Elbow curve: no sharp corner, a gentle bend after k = 4")
fig.tight_layout()
fig.savefig(OUT / "elbow.png")
plt.close(fig)

# ---------------------------------------------------------------- 2. group profiles
profile = shows.groupby("kmeans")[FEATURES].mean()
profile["kids_tag_pct"] = shows.groupby("kmeans")["kids_tag"].mean() * 100
sizes = shows.groupby("kmeans").size()
z = (profile - profile.mean()) / profile.std()          # colour = above / below the other groups
diverging = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#d93a3b"])
cols = ["seasons", "release year", "age level\n(0 kids – 3 adult)", "genre tags", "countries", "Kids' TV tag %"]
fmt = ["{:.1f}", "{:.0f}", "{:.1f}", "{:.1f}", "{:.1f}", "{:.0f}%"]

fig, ax = plt.subplots(figsize=(9.5, 3.6))
ax.imshow(z.values, cmap=diverging, vmin=-1.6, vmax=1.6, aspect="auto")
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j, i, fmt[j].format(profile.iat[i, j]), ha="center", va="center", color=INK, fontsize=11)
ax.set_xticks(range(len(cols)), cols)
ax.set_yticks(range(K), [f"{n}  (n={sizes[i]:,})" for i, n in enumerate(NAMES)])
ax.tick_params(length=0)
ax.xaxis.tick_top()
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, z.shape[1]), minor=True)
ax.set_yticks(np.arange(-0.5, K), minor=True)
ax.grid(which="minor", color="white", linewidth=3)
ax.tick_params(which="minor", length=0)
ax.set_title("What each K-Means group looks like (group averages)", pad=38)
fig.set_size_inches(9.5, 3.9)
fig.text(0.01, 0.02, "Cell colour: red = higher than the other groups, blue = lower. "
         "The Kids' TV tag was used only to name groups, never to build them.", color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "group_profiles.png")
plt.close(fig)

# ---------------------------------------------------------------- 3. K-Means vs Ward
cross = pd.crosstab(shows["kmeans"], shows["ward"])
share = cross.div(cross.sum(axis=1), axis=0)
sequential = LinearSegmentedColormap.from_list("seq", ["#f7fbff", "#9dc8f7", "#257de0", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.imshow(share.values, cmap=sequential, vmin=0, vmax=1, aspect="auto")
for i in range(K):
    for j in range(K):
        v = cross.iat[i, j]
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=11,
                color="white" if share.iat[i, j] > 0.55 else INK)
ax.set_xticks(range(K), [f"Ward {j}" for j in range(K)])
ax.set_yticks(range(K), NAMES)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, K), minor=True)
ax.set_yticks(np.arange(-0.5, K), minor=True)
ax.grid(which="minor", color="white", linewidth=3)
ax.tick_params(which="minor", length=0)
fig.suptitle("Do two methods agree? K-Means (rows) vs Ward (columns)", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
fig.text(0.01, 0.02, "Shading = share of the K-Means group in that column. "
         "One dark cell per row = a solid group; a split row = a fuzzy one.", color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
fig.savefig(OUT / "kmeans_vs_ward.png")
plt.close(fig)

# ---------------------------------------------------------------- 4. dendrogram
sample = shows.sample(40, random_state=SEED)
links = linkage(X[sample.index], method="ward")
set_link_color_palette(CATEGORICAL)
fig, ax = plt.subplots(figsize=(13, 5.5))
dendrogram(links, labels=[t[:24] for t in sample["title"]], leaf_rotation=90, leaf_font_size=8,
           color_threshold=links[-(K - 1), 2], above_threshold_color="#9c9c9c", ax=ax)
ax.axhline(links[-(K - 1), 2] - 0.15, color=INK2, linewidth=1, linestyle="--")
ax.text(ax.get_xlim()[1], links[-(K - 1), 2] - 0.35, f"cut into {K} groups  ", ha="right", va="top", color=INK2)
ax.set_ylabel("join height (how different the groups were)")
ax.set_title(f"Hierarchical clustering (Ward) on a sample of 40 shows: top join at {links[-1, 2]:.2f}")
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "dendrogram.png")
plt.close(fig)

print("saved:", sorted(p.name for p in OUT.glob("*.png")))

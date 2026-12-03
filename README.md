# Grouping 2,400 TV Shows Without Labels: Unsupervised Clustering of a Streaming Catalogue

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sk122521/netflix-tv-show-clustering/blob/main/Netflix-style-intelligence-learning--Clustering.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?logo=pandas&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

> A streaming catalogue team had about 2,400 untagged TV shows. Working only from five numeric features per show, with no genre labels, I used **K-Means** and **hierarchical (Ward) clustering** to find **four groups** that could become home-screen rows. I then checked how far the two methods agree and set out what the groups can and cannot be used for.

![Group profiles](images/group_profiles.png)

---

## Contents
- [The business question](#the-business-question)
- [Data](#data)
- [Approach](#approach)
- [Results](#results)
- [What the team can and cannot use this for](#what-the-team-can-and-cannot-use-this-for)
- [How to run it](#how-to-run-it)
- [Repository structure](#repository-structure)
- [Skills demonstrated](#skills-demonstrated)

---

## The business question
The catalogue team of a Netflix-style streaming service asked three questions:

1. **Do the TV shows fall into a few natural groups**, built only from numbers about each show, with no genre tags?
2. **How many groups make sense, and what are they?**
3. **Do two different methods agree, and which groups can the team trust?**

## Data
| | |
|---|---|
| Source | Public Netflix titles snapshot (TidyTuesday 2021, week 17), titles added up to January 2021 |
| Rows | 7,787 titles, of which **2,410 TV shows**; **2,408** kept after dropping 2 with no age rating |
| File | `netflix_titles.csv`, included in this repository so the notebook runs as is |
| Caveat | It lists what was *available*, not what anyone *watched*, and it is not Netflix's internal data |

**Five features engineered from raw text columns**

| Feature | Built from | How |
|---|---|---|
| `seasons` | `duration` (`"4 Seasons"`) | number extracted with a regex |
| `release_year` | `release_year` | used as is |
| `maturity` | `rating` (TV-Y … TV-MA) | mapped to an ordinal age level: 0 kids, 1 parental guidance, 2 teens, 3 adults |
| `n_genres` | `listed_in` | number of comma-separated genre tags |
| `n_countries` | `country` | number of countries; a missing country counts as 1 (277 shows) |

Genre **tags** were never used to build the groups. The `Kids' TV` tag was used only afterwards, as an outside check when naming them.

## Approach
```
raw CSV ─► filter TV shows ─► feature engineering ─► StandardScaler ─► K-Means (k = 1…8, elbow) ─► choose k = 4
                                                                    └► Ward hierarchical clustering ─► cross-table vs K-Means
                                                                    └► ablation: re-run without n_countries
```
1. **Showed why scaling matters.** K-Means on the *unscaled* data split the shows almost entirely by `release_year` (centres at roughly 1965, 2000, 2013 and 2018), because years are much bigger numbers than a 0–3 age level. After `StandardScaler` (mean 0, spread 1), every feature counts equally in the distance.
2. **Chose k with the elbow method plus a sense check.** The elbow has no sharp corner, so I picked **k = 4**, the first point where the gains slow down (the drops go 1,447 → 1,427 → **967**). At k = 4, each group stands apart on a different feature and can be named.
3. **Profiled and named the groups** from their averages. Only after that did I check them against the `Kids' TV` tag.
4. **Validated with a second method.** I ran Ward hierarchical clustering, first on a 40-show sample (dendrogram) and then on all shows, and cross-tabulated it against K-Means.
5. **Ablation.** I re-ran K-Means without `n_countries` to see how much that one feature shapes the groups.

All runs are reproducible: `random_state=42`, `n_init=10`.

## Results

### Choosing k
![Elbow curve](images/elbow.png)

| k | 1 | 2 | 3 | **4** | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Inertia | 12,040 | 9,427 | 7,980 | **6,553** | 5,586 | 4,679 | 4,260 | 3,936 |

### The four groups
| # | Name | Shows | What defines it |
|---|---|---|---|
| 0 | **Recent teen and adult shows, mostly one season** | 1,586 | age level 2.5, 1.4 seasons, released ~2017, most genre tags (2.6), only 0.9% tagged Kids' TV |
| 1 | **Kids and family shows** | 596 | lowest age level (0.5), fewest genre tags (1.6), **58.9%** tagged Kids' TV |
| 2 | **Long-running series** | 160 | **6.3 seasons** on average vs 1.4–2.0 elsewhere, oldest group (~2010) |
| 3 | **International co-productions** | 66 | **every show lists 3+ countries** (average 3.5); low age level (1.2), 51.5% tagged Kids' TV |

### Do the two methods agree?
![K-Means vs Ward](images/kmeans_vs_ward.png)

- **Solid:** international co-productions (65 of 66 in the same Ward group) and long-running series (139 of 160).
- **Fuzzy:** Ward put 454 of the 1,586 mainstream teen/adult shows together with 535 kids shows. So the boundary between "mainstream" and "kids" depends on the method.

![Dendrogram](images/dendrogram.png)

In the 40-show sample, the top join (height **9.38**) is much taller than the next one (6.22). The clearest single split is a branch of kids shows against everything else.

### Ablation: does `n_countries` matter?
| | Group sizes (k = 4) |
|---|---|
| With `n_countries` | 1,586 · 596 · 160 · 66 |
| Without `n_countries` | 1,594 · 593 · 162 · 59 |

The sizes barely move, but **the smallest group changes meaning**. Without `n_countries` it becomes a group of older shows (average year 1991) and holds only 8 of the 66 co-productions. **Similar cluster sizes do not mean the clusters are the same**, so always check who moved.

## What the team can and cannot use this for
**Can:** use group 3 (international co-productions), the most stable group across methods, to seed a trial home-screen row such as "Made across borders". Use the group profiles as a starting point for manual tagging.

**Cannot:**
- say what viewers watch or like, because the data has no viewing information;
- treat four groups as *the* true categories, because k is a judgement and the elbow has no sharp corner;
- claim the platform uses these groups.

Groups also hide odd members: some teen-rated shows sit in the kids group, and some single-season titles sit in the long-running group.

## How to run it
**Option 1: Google Colab (no setup)**
1. Click the *Open in Colab* badge above.
2. Add a new cell at the very top and run it. It downloads the dataset from this repository:
   ```python
   !wget -q https://raw.githubusercontent.com/Sk122521/netflix-tv-show-clustering/main/netflix_titles.csv
   ```
3. Choose *Runtime → Run all*.

**Option 2: locally**
```bash
git clone https://github.com/Sk122521/netflix-tv-show-clustering.git
cd netflix-tv-show-clustering
pip install -r requirements.txt
jupyter notebook Netflix-style-intelligence-learning--Clustering.ipynb
python src/make_figures.py          # optional: rebuild the README figures
```
Tested with pandas 3.0.5, scikit-learn 1.9.1, SciPy 1.18 and Python 3.13. Any pandas ≥ 2.2 and scikit-learn ≥ 1.6 should give the same numbers.

## Repository structure
```
netflix-tv-show-clustering/
├── Netflix-style-intelligence-learning--Clustering.ipynb   # full analysis, run top to bottom with outputs
├── netflix_titles.csv         # the dataset (7,787 titles)
├── src/
│   └── make_figures.py        # recreates the figures in images/
├── images/                    # figures used in this README
├── requirements.txt
├── .gitignore                 # ignores Python/Jupyter clutter
├── LICENSE                    # MIT (code only)
└── README.md
```
The dataset is included so the notebook runs out of the box. Its licence terms have not been confirmed; it is shared here only to make this course project reproducible.

## Skills demonstrated
- **Feature engineering** from messy text columns: regex extraction, ordinal encoding, counting list items, handling missing values
- **Unsupervised learning**: K-Means, the elbow method, Ward agglomerative clustering, dendrograms
- **Model validation without labels**: cross-method agreement, an ablation study, an external tag used only after the fact
- **Reproducibility**: fixed seeds, pinned settings, assertions that check reported numbers against computed ones
- **Communication**: turning cluster statistics into named segments, a business recommendation and honest limitations

---
**Author:** Saket Kumar · [LinkedIn](https://www.linkedin.com/in/saket-kumar-10460918a) · [Email](mailto:<Kumarsaket670@gmail.com>)

*This was built as a course project. Netflix is used only as the setting; this work is not affiliated with or endorsed by Netflix.*

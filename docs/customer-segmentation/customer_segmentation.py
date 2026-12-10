# -*- coding: utf-8 -*-
"""CDACL-002 Customer Segmentation - corrected, clean script.

Runs top to bottom in Google Colab or any Python 3 environment.
Requires shopping_table.csv (semicolon separated) in the working directory.
"""

# %% [markdown]
# # CDACL-002 – Customer Segmentation (corrected notebook)
#
# **Goal:** a clean, end-to-end K-Means (K = 4) analysis whose *actual* outputs can be compared with the finalised PPT and Analysis Report.
#
# * The PPT, the Analysis Report and the dataset are **never modified** – the data file is opened read-only and a hash check at the end proves it is unchanged.
# * No result is hard-coded or forced. Values quoted from the PPT/Report are kept in one place (as *expected* values) and compared with what the code computes. Any difference is reported as `MISMATCH`.

# %%
import os, hashlib, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

RANDOM_STATE = 42          # seed of the final K-Means model
STABILITY_SEEDS = [0, 1, 2, 3, 4]   # five seeds for ARI stability

# Works both in Google Colab and in a normal Jupyter / Python environment
try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# Collects every "expected (PPT/Report) vs actual (Python)" check for the final summary
comparison_rows = []
def add_check(section, item, expected, actual, ok):
    comparison_rows.append({
        "Section": section, "Item": item,
        "Expected (PPT/Report)": expected, "Actual (Python)": actual,
        "Status": "MATCH" if ok else "MISMATCH"})

# %% [markdown]
# ## 1. Load the dataset (read-only)
# The file is semicolon-separated (`sep=';'`). The original notebook first read it with the default separator and then again with `sep=';'`; only the correct read is kept.

# %%
DATA_FILE = "shopping_table.csv"

if not os.path.exists(DATA_FILE) and IN_COLAB:
    files.upload()                      # upload shopping_table.csv when running in Colab
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Place {DATA_FILE} next to this notebook (or upload it in Colab).")

def file_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()
md5_at_start = file_md5(DATA_FILE)

raw_df = pd.read_csv(DATA_FILE, sep=";")
df = raw_df.copy()                      # all work happens on the copy; raw_df is never changed

print("Dataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nData types:")
print(df.dtypes)
print(df.head())

# %% [markdown]
# ## 2. Data quality checks
# Nothing is deleted or altered here – the checks only confirm that all records are valid.

# %%
print("Total records           :", len(df))
print("Total attributes        :", df.shape[1])
print("Missing values          :", int(df.isnull().sum().sum()))
print("Duplicate rows          :", int(df.duplicated().sum()))
print("Duplicate Customer_IDs  :", int(df["Customer_ID"].duplicated().sum()))
print("Unique locations        :", df["Location"].nunique())

add_check("Data", "Records", 3900, len(df), len(df) == 3900)
add_check("Data", "Attributes", 19, df.shape[1], df.shape[1] == 19)
add_check("Data", "Missing values", 0, int(df.isnull().sum().sum()), df.isnull().sum().sum() == 0)
add_check("Data", "Duplicate customer IDs", 0, int(df["Customer_ID"].duplicated().sum()),
          df["Customer_ID"].duplicated().sum() == 0)
add_check("Data", "U.S. states", 50, df["Location"].nunique(), df["Location"].nunique() == 50)

# %% [markdown]
# ## 3. Gender, Subscription_Status and Discount_Applied analysis
# (The original notebook printed the same group summary twice; it is now shown once.)

# %%
P = "Purchase_Amount_USD"

for col in ["Gender", "Subscription_Status", "Discount_Applied", "Promo_Code_Used"]:
    print(f"\n{col}:")
    print(df[col].value_counts())

print("\nGender x Subscription_Status vs Discount_Applied:")
print(pd.crosstab([df["Gender"], df["Subscription_Status"]], df["Discount_Applied"]))

segment_summary = (df.groupby(["Gender", "Subscription_Status", "Discount_Applied"])[P]
                     .agg(Customer_Count="count", Average_Purchase="mean").round(2))
print("\nCustomers and average purchase by Gender / Subscription / Discount:")
print(segment_summary)

# Rule checks behind the segments
promo_same = (df["Promo_Code_Used"] == df["Discount_Applied"]).all()
women_discounted = int(((df["Gender"] == "Female") & (df["Discount_Applied"] == "Yes")).sum())
subs_not_discounted = int(((df["Subscription_Status"] == "Yes") & (df["Discount_Applied"] == "No")).sum())
print("\nPromo_Code_Used identical to Discount_Applied :", promo_same)
print("Women who received a discount                 :", women_discounted)
print("Subscribers who did NOT receive a discount     :", subs_not_discounted)
add_check("Data", "Promo code duplicates discount", "Yes", "Yes" if promo_same else "No", promo_same)
add_check("Segments", "Women discounted (report: none)", 0, women_discounted, women_discounted == 0)
add_check("Segments", "Subscribers not discounted (report: none)", 0, subs_not_discounted, subs_not_discounted == 0)

# %% [markdown]
# ## 4. Feature engineering for K-Means
# * `Frequency_of_Purchases` is converted to **purchases per year** (the report states this) and log-transformed so that "Weekly = 52" does not dominate "Annually = 1".
# * Gender, Subscription_Status and Discount_Applied are binary (0/1).
# * `Promo_Code_Used` is excluded because it is identical to `Discount_Applied` (checked above).
# * All 8 features are standardised, so every feature has the same weight.

# %%
PURCHASES_PER_YEAR = {
    "Weekly": 52, "Bi-Weekly": 26, "Fortnightly": 26, "Monthly": 12,
    "Quarterly": 4, "Every 3 Months": 4, "Annually": 1,
}
unmapped = set(df["Frequency_of_Purchases"].unique()) - set(PURCHASES_PER_YEAR)
assert not unmapped, f"Unmapped frequency labels: {unmapped}"

df["Purchases_Per_Year"] = df["Frequency_of_Purchases"].map(PURCHASES_PER_YEAR)
df["Log_Purchases_Per_Year"] = np.log(df["Purchases_Per_Year"])
df["Is_Male"] = (df["Gender"] == "Male").astype(int)
df["Is_Subscribed"] = (df["Subscription_Status"] == "Yes").astype(int)
df["Is_Discounted"] = (df["Discount_Applied"] == "Yes").astype(int)

FEATURES = ["Age", "Purchase_Amount_USD", "Review_Rating", "Previous_Purchases",
            "Log_Purchases_Per_Year", "Is_Male", "Is_Subscribed", "Is_Discounted"]
assert df[FEATURES].notna().all().all(), "Missing values in clustering features"

X = StandardScaler().fit_transform(df[FEATURES])
print("Clustering matrix shape:", X.shape, "(all", len(df), "records are used)")

# %% [markdown]
# ## 5. Choosing K – elbow, silhouette and stability (ARI)
# * **Silhouette** is computed on the same scaled feature matrix that K-Means uses (all 3,900 records).
# * **Stability (ARI)**: K-Means is re-run with five different seeds; each run is compared with the first seed's labelling using the Adjusted Rand Index (1.0 = identical groups). The mean pairwise ARI is shown as an additional, stricter view.

# %%
k_rows, fitted = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
    seed_labels = [KMeans(n_clusters=k, random_state=s, n_init=10).fit_predict(X) for s in STABILITY_SEEDS]
    ari_vs_first = np.mean([adjusted_rand_score(seed_labels[0], l) for l in seed_labels[1:]])
    ari_pairwise = np.mean([adjusted_rand_score(seed_labels[i], seed_labels[j])
                            for i in range(len(seed_labels)) for j in range(i + 1, len(seed_labels))])
    k_rows.append({"K": k, "WCSS (inertia)": km.inertia_,
                   "Silhouette": silhouette_score(X, km.labels_),
                   "ARI vs first seed": ari_vs_first, "ARI mean pairwise": ari_pairwise})
k_table = pd.DataFrame(k_rows).set_index("K")
print(k_table.round(3))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(k_table.index, k_table["WCSS (inertia)"], marker="o"); ax[0].set_title("Elbow (WCSS)")
ax[1].plot(k_table.index, k_table["Silhouette"], marker="o", color="tab:green"); ax[1].set_title("Silhouette score")
ax[2].plot(k_table.index, k_table["ARI vs first seed"], marker="o", color="tab:red"); ax[2].set_title("Stability (ARI, 5 seeds)")
for a in ax:
    a.set_xlabel("K"); a.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Final model – K-Means with exactly 4 clusters

# %%
K = 4
kmeans = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10)
df["Cluster"] = kmeans.fit_predict(X)

n_clusters_found = df["Cluster"].nunique()
print("Number of clusters produced by K-Means:", n_clusters_found)
assert n_clusters_found == 4, "K-Means did not return four clusters"
print("Records clustered:", int(df["Cluster"].notna().sum()), "of", len(df))
print("\nCustomers per cluster:")
print(df["Cluster"].value_counts().sort_index())

sil_k4 = silhouette_score(X, df["Cluster"])
print(f"\nSilhouette score (K=4): {sil_k4:.3f}")

# %% [markdown]
# ### 6.1 Name the clusters from their actual profile
# Names are assigned from what each cluster contains (majority gender / subscription / discount) – never from the document values.

# %%
def name_cluster(g):
    female = (g["Gender"] == "Female").mean()
    subscribed = (g["Subscription_Status"] == "Yes").mean()
    discounted = (g["Discount_Applied"] == "Yes").mean()
    if female >= 0.5:
        return "Women Full-Price Shoppers"
    if subscribed >= 0.5:
        return "Subscribed Deal Members"
    if discounted >= 0.5:
        return "Discount-Led Non-Subscribers"
    return "Full-Price Male Non-Subscribers"

cluster_names = {c: name_cluster(g) for c, g in df.groupby("Cluster")}
assert len(set(cluster_names.values())) == 4, "Cluster profiles do not give four distinct segments"
df["Segment"] = df["Cluster"].map(cluster_names)

SEGMENT_ORDER = ["Women Full-Price Shoppers", "Subscribed Deal Members",
                 "Discount-Led Non-Subscribers", "Full-Price Male Non-Subscribers"]

# Profile purity: share of each cluster that fits its label
profile = df.groupby(["Cluster", "Segment"]).agg(
    Customers=("Customer_ID", "count"),
    Pct_Female=("Is_Male", lambda s: round(100 * (1 - s.mean()), 1)),
    Pct_Subscribed=("Is_Subscribed", lambda s: round(100 * s.mean(), 1)),
    Pct_Discounted=("Is_Discounted", lambda s: round(100 * s.mean(), 1))).reset_index()
print(profile.to_string(index=False))

combo = df["Gender"] + "|" + df["Subscription_Status"] + "|" + df["Discount_Applied"]
ari_vs_combo = adjusted_rand_score(combo, df["Cluster"])
print("\nGender x Subscription x Discount combinations in the data:", combo.nunique())
print(f"Agreement between K-Means clusters and those combinations (ARI): {ari_vs_combo:.3f}")

# %% [markdown]
# ## 7. Cluster-wise customer count and average purchase spending

# %%
total_customers, total_revenue = len(df), df[P].sum()

seg = df.groupby("Segment").agg(
    Cluster=("Cluster", "first"),
    Customers=("Customer_ID", "count"),
    Total_Revenue=(P, "sum"),
    Average_Purchase=(P, "mean"),
    Average_Age=("Age", "mean"),
    Average_Rating=("Review_Rating", "mean"),
    Average_Previous_Purchases=("Previous_Purchases", "mean")).reindex(SEGMENT_ORDER)
seg["Pct_Customers"] = 100 * seg["Customers"] / total_customers
seg["Pct_Revenue"] = 100 * seg["Total_Revenue"] / total_revenue

print("ACTUAL OUTPUT – FOUR CLUSTERS")
print(seg.round(2).to_string())
print("\nTotal customers:", int(seg["Customers"].sum()), "| Total revenue: $", int(seg["Total_Revenue"].sum()))

# %% [markdown]
# ## 8. Expected (PPT / Report) vs actual (Python) – the four segments
# The *expected* figures below are copied from PPT slide 10 and Report section 8.2. The *actual* figures come from the table above.

# %%
EXPECTED_SEGMENTS = {   # customers, % customers, % revenue, average purchase (PPT slide 10 / Report 8.2)
    "Women Full-Price Shoppers":       (1248, 32, 32, 60.25),
    "Subscribed Deal Members":         (1053, 27, 27, 59.49),
    "Discount-Led Non-Subscribers":    (624, 16, 16, 58.92),
    "Full-Price Male Non-Subscribers": (975, 25, 25, 59.98),
}
rows = []
for name, (e_n, e_pc, e_pr, e_avg) in EXPECTED_SEGMENTS.items():
    a = seg.loc[name]
    checks = [("Customers", e_n, int(a["Customers"]), int(a["Customers"]) == e_n),
              ("% of customers", f"{e_pc}%", f"{a['Pct_Customers']:.1f}%", round(a["Pct_Customers"]) == e_pc),
              ("% of revenue", f"{e_pr}%", f"{a['Pct_Revenue']:.1f}%", round(a["Pct_Revenue"]) == e_pr),
              ("Avg purchase ($)", f"{e_avg:.2f}", f"{a['Average_Purchase']:.2f}", round(a["Average_Purchase"], 2) == e_avg)]
    for metric, exp, act, ok in checks:
        rows.append({"Segment": name, "Metric": metric, "Expected": exp, "Actual": act,
                     "Status": "MATCH" if ok else "MISMATCH"})
        add_check("Segments", f"{name} – {metric}", exp, act, ok)
segment_comparison = pd.DataFrame(rows)
print(segment_comparison.to_string(index=False))
print("\nSegments matching:", (segment_comparison["Status"] == "MATCH").sum(), "of", len(segment_comparison))

# %% [markdown]
# ## 9. Silhouette score and ARI stability vs the documents

# %%
sil4 = k_table.loc[4, "Silhouette"]
ari4 = k_table.loc[4, "ARI vs first seed"]
ari5 = k_table.loc[5, "ARI vs first seed"]
best_k = k_table["Silhouette"].idxmax()

add_check("Clustering", "Number of clusters", 4, n_clusters_found, n_clusters_found == 4)
add_check("Clustering", "Silhouette at K=4", "0.191", f"{sil4:.3f}", round(sil4, 3) == 0.191)
add_check("Clustering", "Stability ARI at K=4", "0.95", f"{ari4:.3f}", round(ari4, 2) == 0.95)
add_check("Clustering", "Stability ARI at K=5", "0.75", f"{ari5:.3f}", round(ari5, 2) == 0.75)
add_check("Clustering", "K=2 has highest silhouette", "Yes", f"K={best_k}", best_k == 2)
gap = abs(k_table.loc[3, "Silhouette"] - sil4)
add_check("Clustering", "K=3 and K=4 nearly tied on silhouette", "nearly tied", f"gap = {gap:.3f}", gap < 0.01)
add_check("Clustering", "Stability drops from K=5", "K=5 < K=4", f"{ari5:.3f} < {ari4:.3f}", ari5 < ari4)

print(f"Silhouette K=4              : {sil4:.3f}   (report: 0.191)")
print(f"Stability ARI K=4 (5 seeds) : {ari4:.3f}   (report: 0.95)")
print(f"Stability ARI K=5 (5 seeds) : {ari5:.3f}   (report: 0.75)")
print(f"Mean pairwise ARI K=4       : {k_table.loc[4, 'ARI mean pairwise']:.3f}   (stricter view, for information)")
print(f"K with the highest silhouette: {best_k}")

# %% [markdown]
# ## 10. Cluster profiles (kept from the original notebook, deduplicated)
# Most common category / season / frequency per cluster and the percentage distribution, with a check that every row adds up to 100 %.

# %%
for col in ["Category", "Season", "Gender", "Subscription_Status", "Discount_Applied", "Frequency_of_Purchases"]:
    print(f"\nMost common {col} per segment:")
    print(df.groupby("Segment")[col].agg(lambda x: x.value_counts().index[0]).reindex(SEGMENT_ORDER))

for col in ["Category", "Season", "Subscription_Status", "Frequency_of_Purchases"]:
    pct = pd.crosstab(df["Segment"], df[col], normalize="index").reindex(SEGMENT_ORDER) * 100
    print(f"\n========== {col} (% within segment) ==========")
    print(pct.round(1))
    assert np.allclose(pct.sum(axis=1), 100), f"{col} percentages do not sum to 100"

print("\nCluster percentages of all customers:")
print((df["Segment"].value_counts(normalize=True).reindex(SEGMENT_ORDER) * 100).round(2))
print("Cluster count total:", int(df["Segment"].value_counts().sum()), "= records", len(df))

# %% [markdown]
# ## 11. What drives the segments?
# Association with the cluster label: **Cramér's V** for categorical variables and **correlation ratio (η)** for numeric variables (0 = none, 1 = perfect). A random forest is then trained on the three leading factors only and scored with 5-fold cross-validation.

# %%
def cramers_v(a, b):
    t = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))))

def corr_ratio(values, groups):
    grand = values.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for _, g in values.groupby(groups))
    return float(np.sqrt(ss_between / ((values - grand) ** 2).sum()))

categorical_vars = ["Gender", "Subscription_Status", "Discount_Applied", "Promo_Code_Used", "Category", "Season",
                    "Location", "Payment_Method", "Preferred_Payment_Method", "Frequency_of_Purchases",
                    "Item_Purchased", "Size", "Color", "Shipping_Type"]
numeric_vars = ["Age", "Purchase_Amount_USD", "Review_Rating", "Previous_Purchases"]

assoc = {c: cramers_v(df[c], df["Cluster"]) for c in categorical_vars}
assoc.update({c: corr_ratio(df[c], df["Cluster"]) for c in numeric_vars})
assoc = pd.Series(assoc).sort_values(ascending=False)
print(assoc.round(3).to_string())

main3 = ["Gender", "Subscription_Status", "Discount_Applied"]
others = assoc.drop(main3 + ["Promo_Code_Used"])   # Promo_Code_Used is a copy of Discount_Applied
add_check("Drivers", "Association of gender, subscription, discount", "1.00", f"min = {assoc[main3].min():.2f}",
          round(assoc[main3].min(), 2) == 1.00)
add_check("Drivers", "Every other variable", "< 0.12", f"max = {others.max():.3f} ({others.idxmax()})", others.max() < 0.12)

rf_X = df[["Is_Male", "Is_Subscribed", "Is_Discounted"]]
rf_acc = cross_val_score(RandomForestClassifier(random_state=RANDOM_STATE), rf_X, df["Cluster"], cv=5).mean()
print(f"\nRandom forest on the 3 factors only – 5-fold CV accuracy: {rf_acc:.1%}")
add_check("Drivers", "Random forest accuracy (3 factors)", "100%", f"{rf_acc:.1%}", round(rf_acc, 4) == 1.0)

# %% [markdown]
# ## 12. Reproducibility check of the other Report / PPT figures
# Every value below is recomputed from the dataset and compared with the document. `MISMATCH` means the stated figure could **not** be reproduced exactly; nothing is adjusted to force a match.

# %%
total = df[P].sum()
disc, full = df[df["Discount_Applied"] == "Yes"], df[df["Discount_Applied"] == "No"]

# --- Discounts -------------------------------------------------------------------------------
add_check("Discount", "Total purchase value ($)", "233,081", f"{total:,}", total == 233081)
add_check("Discount", "Purchase value without discount ($)", "133,670", f"{full[P].sum():,}", full[P].sum() == 133670)
add_check("Discount", "Share of purchases discounted", "43%", f"{len(disc)/len(df):.1%}", round(100 * len(disc) / len(df)) == 43)
add_check("Discount", "Avg purchase discounted ($)", "59.28", f"{disc[P].mean():.2f}", round(disc[P].mean(), 2) == 59.28)
add_check("Discount", "Avg purchase full price ($)", "60.13", f"{full[P].mean():.2f}", round(full[P].mean(), 2) == 60.13)
p_t = stats.ttest_ind(disc[P], full[P]).pvalue
add_check("Discount", "t-test p (spend)", "0.27", f"{p_t:.3f}", round(p_t, 2) == 0.27)
add_check("Discount", "Avg rating discounted vs full", "3.74 vs 3.76",
          f"{disc['Review_Rating'].mean():.2f} vs {full['Review_Rating'].mean():.2f}",
          (round(disc["Review_Rating"].mean(), 2), round(full["Review_Rating"].mean(), 2)) == (3.74, 3.76))
p_r = stats.ttest_ind(disc["Review_Rating"], full["Review_Rating"]).pvalue
add_check("Discount", "t-test p (rating)", "0.44", f"{p_r:.3f}", round(p_r, 2) == 0.44)
ct = pd.crosstab(df["Category"], df["Discount_Applied"])
rate = ct["Yes"] / ct.sum(axis=1)
add_check("Discount", "Discount rate by category", "42-44%", f"{rate.min():.1%}-{rate.max():.1%}",
          round(100 * rate.min()) == 42 and round(100 * rate.max()) == 44)
p_c = stats.chi2_contingency(ct)[1]
add_check("Discount", "Chi-square p (discount vs category)", "0.75", f"{p_c:.3f}", round(p_c, 2) == 0.75)

# --- Categories, seasons, locations ----------------------------------------------------------
cat_n = df["Category"].value_counts()
add_check("Category", "Clothing purchases (most)", 1737, int(cat_n["Clothing"]), cat_n["Clothing"] == 1737 and cat_n.idxmax() == "Clothing")
add_check("Category", "Outerwear purchases (fewest)", 324, int(cat_n["Outerwear"]), cat_n["Outerwear"] == 324 and cat_n.idxmin() == "Outerwear")
add_check("Category", "Best-rated category", "Footwear", df.groupby("Category")["Review_Rating"].mean().idxmax(),
          df.groupby("Category")["Review_Rating"].mean().idxmax() == "Footwear")

season = df.groupby("Season")[P].agg(["count", "sum", "mean"])
add_check("Season", "Fall total spend ($, highest)", "60,018", f"{season.loc['Fall','sum']:,}",
          season.loc["Fall", "sum"] == 60018 and season["sum"].idxmax() == "Fall")
add_check("Season", "Spring purchases (most)", 999, int(season.loc["Spring", "count"]),
          season.loc["Spring", "count"] == 999 and season["count"].idxmax() == "Spring")
add_check("Season", "Avg purchase Fall vs Summer ($)", "61.56 vs 58.41",
          f"{season.loc['Fall','mean']:.2f} vs {season.loc['Summer','mean']:.2f}",
          (round(season.loc["Fall", "mean"], 2), round(season.loc["Summer", "mean"], 2)) == (61.56, 58.41))
p_s = stats.f_oneway(*[g[P] for _, g in df.groupby("Season")]).pvalue
add_check("Season", "ANOVA p (season)", "0.011", f"{p_s:.4f}", round(p_s, 3) == 0.011)
a, b = df[df["Season"] == "Fall"][P], df[df["Season"] == "Summer"][P]
pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
d = (a.mean() - b.mean()) / pooled
add_check("Season", "Effect size (Cohen's d) Fall vs Summer", "0.13", f"{d:.3f}", round(d, 2) == 0.13)

by_cs = df.pivot_table(index="Category", columns="Season", values=P, aggfunc="sum")
idx = (by_cs.div(by_cs.mean(axis=1), axis=0) - 1) * 100
for cat_, seas, exp in [("Outerwear", "Fall", 13.6), ("Footwear", "Winter", -6.0),
                        ("Accessories", "Spring", -8.3), ("Clothing", "Summer", -11.5)]:
    add_check("Season", f"Seasonal index {cat_} / {seas} (%)", f"{exp:+.1f}", f"{idx.loc[cat_, seas]:+.1f}",
              round(idx.loc[cat_, seas], 1) == exp)

state = df.groupby("Location")[P].agg(["count", "sum"])
add_check("Location", "Top-spending state", "Montana ($5,784)", f"{state['sum'].idxmax()} (${state['sum'].max():,})",
          state["sum"].idxmax() == "Montana" and state["sum"].max() == 5784)
r_state = np.corrcoef(state["count"], state["sum"])[0, 1]
add_check("Location", "Correlation purchases vs revenue by state", "0.90", f"{r_state:.3f}", round(r_state, 2) == 0.90)
add_check("Location", "Purchases per state", "60-100", f"{state['count'].min()}-{state['count'].max()}",
          state["count"].min() >= 60 and state["count"].max() <= 100)

CENSUS_REGIONS = {
    "Northeast": ["Connecticut", "Maine", "Massachusetts", "New Hampshire", "Rhode Island", "Vermont",
                  "New Jersey", "New York", "Pennsylvania"],
    "Midwest": ["Illinois", "Indiana", "Michigan", "Ohio", "Wisconsin", "Iowa", "Kansas", "Minnesota",
                "Missouri", "Nebraska", "North Dakota", "South Dakota"],
    "South": ["Delaware", "Florida", "Georgia", "Maryland", "North Carolina", "South Carolina", "Virginia",
              "West Virginia", "Alabama", "Kentucky", "Mississippi", "Tennessee", "Arkansas", "Louisiana",
              "Oklahoma", "Texas", "District of Columbia"],
    "West": ["Arizona", "Colorado", "Idaho", "Montana", "Nevada", "New Mexico", "Utah", "Wyoming",
             "Alaska", "California", "Hawaii", "Oregon", "Washington"]}
state_to_region = {s: r for r, lst in CENSUS_REGIONS.items() for s in lst}
df["Region"] = df["Location"].map(state_to_region)
assert df["Region"].notna().all(), "Unmapped state"

# --- Card spend and age (card = Credit Card + Debit Card in Payment_Method) --------------------
CARD = ["Credit Card", "Debit Card"]
card = df[df["Payment_Method"].isin(CARD)].copy()
pay_sum = df.groupby("Payment_Method")[P].sum()
add_check("Card/Age", "Credit Card total ($, leading method)", "42,567", f"{pay_sum['Credit Card']:,}",
          pay_sum["Credit Card"] == 42567 and pay_sum.idxmax() == "Credit Card")
add_check("Card/Age", "Share of purchases made with a card", "34%", f"{len(card)/len(df):.1%}", round(100 * len(card) / len(df)) == 34)
add_check("Card/Age", "Card spend ($)", "79,685", f"{card[P].sum():,}", card[P].sum() == 79685)

AGE_BINS, AGE_LABELS = [17, 25, 35, 45, 55, 70], ["18-25", "26-35", "36-45", "46-55", "56-70"]
df["Age_Group"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
card["Age_Group"] = pd.cut(card["Age"], bins=AGE_BINS, labels=AGE_LABELS)
age_all = df.groupby("Age_Group", observed=True)[P].sum()
age_card = card.groupby("Age_Group", observed=True)[P].agg(["sum", "mean"])
add_check("Card/Age", "Ages 56-70 total spend ($)", "65,256", f"{age_all['56-70']:,}", age_all["56-70"] == 65256)
add_check("Card/Age", "Ages 56-70 card spend ($)", "21,549", f"{age_card.loc['56-70','sum']:,}", age_card.loc["56-70", "sum"] == 21549)
sh_c = (df["Age_Group"] == "56-70").mean()
sh_s = age_card.loc["56-70", "sum"] / card[P].sum()
add_check("Card/Age", "Share of customers, ages 56-70", "28%", f"{sh_c:.1%}", round(100 * sh_c) == 28)
add_check("Card/Age", "Share of card spend, ages 56-70", "27%", f"{sh_s:.1%}", round(100 * sh_s) == 27)
add_check("Card/Age", "Avg card purchase per age group ($)", "58-62", f"{age_card['mean'].min():.2f}-{age_card['mean'].max():.2f}",
          round(age_card["mean"].min()) == 58 and round(age_card["mean"].max()) == 62)
add_check("Card/Age", "Avg card purchase, ages 18-25 ($)", "61.90", f"{age_card.loc['18-25','mean']:.2f}",
          round(age_card.loc["18-25", "mean"], 2) == 61.90)
p_a = stats.f_oneway(*[g[P] for _, g in card.groupby("Age_Group", observed=True)]).pvalue
add_check("Card/Age", "ANOVA p (card purchase by age; 5 age bands)", "0.55", f"{p_a:.3f}", round(p_a, 2) == 0.55)

reg_card = card.groupby("Region")[P].sum()
add_check("Location", "South card spend ($, highest)", "25,840", f"{reg_card['South']:,}",
          reg_card["South"] == 25840 and reg_card.idxmax() == "South")
add_check("Location", "Northeast card spend ($, lowest)", "13,634", f"{reg_card['Northeast']:,}",
          reg_card["Northeast"] == 13634 and reg_card.idxmin() == "Northeast")
reg_mean = df.groupby("Region")[P].mean()
add_check("Location", "Regional avg purchase ($)", "58-61", f"{reg_mean.min():.2f}-{reg_mean.max():.2f}",
          round(reg_mean.min()) >= 58 and round(reg_mean.max()) <= 61)
p_reg = stats.f_oneway(*[g[P] for _, g in df.groupby("Region")]).pvalue
add_check("Location", "ANOVA p (region; U.S. Census regions)", "0.36", f"{p_reg:.3f}", round(p_reg, 2) == 0.36)

check_df = pd.DataFrame([r for r in comparison_rows if r["Section"] not in ("Segments",)])
print(check_df.to_string(index=False))

# %% [markdown]
# ## 13. Why the original K = 3 code was replaced
# The original notebook clustered with one-hot encoded categories and K = 3, which cannot produce the four documented segments. For transparency, the same K = 4 test is run on the *old* feature set.

# %%
old_num = ["Age", "Purchase_Amount_USD", "Previous_Purchases", "Review_Rating"]
old_cat = ["Gender", "Category", "Season", "Subscription_Status", "Discount_Applied",
           "Promo_Code_Used", "Frequency_of_Purchases", "Payment_Method"]
X_old = pd.concat([pd.DataFrame(StandardScaler().fit_transform(df[old_num]), columns=old_num),
                   pd.get_dummies(df[old_cat].astype(str)).astype(float)], axis=1)
old_labels = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10).fit_predict(X_old)
print("Original feature set, K=4:")
print(f"  silhouette                       = {silhouette_score(X_old, old_labels):.3f}   (report: 0.191)")
print(f"  ARI vs Gender/Subscription/Discount segments = {adjusted_rand_score(combo, old_labels):.3f}   (needed: 1.0)")
print("  cluster sizes:", sorted(np.bincount(old_labels)), "(report: 624 / 975 / 1,053 / 1,248)")

# %% [markdown]
# ## 14. Final summary – expected vs actual

# %%
summary = pd.DataFrame(comparison_rows)
print(summary.to_string(index=False))

print("\nResult by section:")
print(summary.groupby(["Section", "Status"]).size().unstack(fill_value=0))
n_match, n_total = (summary["Status"] == "MATCH").sum(), len(summary)
print(f"\n{n_match} of {n_total} checks reproduce the PPT / Report exactly at the precision stated.")

mism = summary[summary["Status"] == "MISMATCH"]
print("\nFigures that could NOT be reproduced from the dataset:")
print(mism.to_string(index=False) if len(mism) else "None")

# %% [markdown]
# ## 15. Save results and confirm the original data is untouched
# Results are written to a **new** file; the original dataset is never overwritten.

# %%
out_cols = [c for c in raw_df.columns] + ["Cluster", "Segment"]
df[out_cols].to_csv("customer_segmentation_results.csv", index=False)
print("Saved: customer_segmentation_results.csv  (", len(df), "rows )")

if IN_COLAB:
    files.download("customer_segmentation_results.csv")

assert raw_df.equals(pd.read_csv(DATA_FILE, sep=";")), "Dataset changed!"
print("Original dataset file unchanged:", file_md5(DATA_FILE) == md5_at_start)
print("Records in = records out:", len(raw_df), "=", len(df))
print("\nNotebook completed without errors.")

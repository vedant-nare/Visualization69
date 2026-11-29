import pandas as pd, numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.manifold import MDS

XLSX = "carnivore_attacks_enriched.xlsx"   # put the file next to this script
raw = pd.read_excel(XLSX, sheet_name="Enriched incidents")
raw["year"] = pd.to_numeric(raw["year"], errors="coerce")
raw["month"] = pd.to_numeric(raw["month"], errors="coerce")
raw["fatal"] = (raw["conflict_end"] == 2).astype(float).where(raw["conflict_end"].notna())  # 1=injury, 2=fatal (CHECK the data dictionary!)

# ---------- T3: country-year panel (context only exists for years WITH attacks, 1990-2018) ----------
CTX = ["forest_area_pct", "agricultural_land_pct", "internet_users_pct", "co2_emissions_tonnes_per_capita"]
ctx = raw.dropna(subset=CTX)
panel = (ctx.groupby(["country", "year"])
            .agg(attacks=("case_id", "size"), **{c: (c, "first") for c in CTX})
            .reset_index())

def spearman_table(df):
    """Spearman rho of attacks vs each indicator, with n."""
    rows = []
    for c in CTX:
        if len(df) >= 5 and df[c].nunique() > 1:
            rows.append((c, df["attacks"].corr(df[c], method="spearman"), len(df)))
        else:
            rows.append((c, np.nan, len(df)))
    return pd.DataFrame(rows, columns=["indicator", "rho", "n"])

# ---------- T5: region profiles ----------
def build_profile(df, unit="macro-area", min_n=20):
    def prop(col):
        t = pd.crosstab(df[unit], df[col], normalize="index"); return t.add_prefix(col + "|")
    df = df.assign(month=df["month"].astype("Int64"))
    prof = pd.concat([prop("species"), prop("hum_activity_macro_categories"),
                      prop("location"), prop("month")], axis=1)
    f = df.groupby(unit)["fatal"].agg(["sum", "count"])
    prof["fatality"] = (f["sum"] + 1) / (f["count"] + 2)       # smoothed
    n = df.groupby(unit).size().rename("n")
    keep = n[n >= min_n].index
    return prof.loc[keep], n.loc[keep]

BLOCKS = ["species", "hum_activity_macro_categories", "location", "month"]
def region_distance(prof, weights):
    regs = prof.index; D = np.zeros((len(regs), len(regs)))
    cols = {b: [c for c in prof.columns if c.startswith(b + "|")] for b in BLOCKS}
    for i, a in enumerate(regs):
        for j, b in enumerate(regs):
            if j <= i: continue
            tot = wsum = 0
            for blk, w in weights.items():
                if blk == "fatality":
                    d = abs(prof.loc[a, "fatality"] - prof.loc[b, "fatality"])
                else:
                    va, vb = prof.loc[a, cols[blk]].values, prof.loc[b, cols[blk]].values
                    if np.nansum(va) == 0 or np.nansum(vb) == 0: continue   # block unrecorded for a region: skip it
                    d = jensenshannon(np.nan_to_num(va), np.nan_to_num(vb), base=2)
                tot += w * d; wsum += w
            D[i, j] = D[j, i] = tot / wsum if wsum else np.nan
    return pd.DataFrame(D, index=regs, columns=regs)

def outlier_score(D, k=3):
    return D.apply(lambda r: np.sort(r.values)[1:k+1].mean(), axis=1)

def mds_xy(D):
    xy = MDS(n_components=2, dissimilarity="precomputed", random_state=0).fit_transform(D.values)
    return pd.DataFrame(xy, index=D.index, columns=["x", "y"])

if __name__ == "__main__":
    print(panel.shape, panel.country.nunique())
    print(spearman_table(panel[panel.country == "India"]))
    prof, n = build_profile(raw[raw.country.notna()], "country", min_n=30)
    W = {"species": 1, "hum_activity_macro_categories": 1, "location": 1, "month": 1, "fatality": 1}
    D = region_distance(prof, W)
    print(n.shape[0], "regions"); print(D["India"].sort_values().head(5)); print(outlier_score(D).sort_values().tail(5))

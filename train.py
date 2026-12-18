import os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing
warnings.filterwarnings("ignore")
try:
    from lightgbm import LGBMRegressor
    GB = lambda: LGBMRegressor(max_depth=3, n_estimators=100, min_child_samples=5, verbose=-1, random_state=42); GBN = "LightGBM"
except ImportError:
    GB = lambda: GradientBoostingRegressor(max_depth=3, n_estimators=100, random_state=42); GBN = "GradientBoosting"

df = pd.read_csv("IMAGINARY-DUMMY_redis_kafka_2025-08_to_2026-07_full_year.csv")
df = df.sort_values(["id", "month"]).reset_index(drop=True)
MONTHS = sorted(df.month.unique()); NM = len(MONTHS)
df["mi"] = df.month.map({m: i for i, m in enumerate(MONTHS)})
import sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "no_rps"   # no_rps | with_rps
OUT = sys.argv[2] if len(sys.argv) > 2 else f"outputs_{MODE}"
if os.path.exists(OUT): sys.exit(f"{OUT} exists - refusing to overwrite")
os.makedirs(f"{OUT}/charts")
VARS = ["cpu_avg", "cpu_max", "mem_avg", "mem_max"] + (["disk_pct_full", "rps", "tps_avg", "tps_max"] if MODE == "with_rps" else [])
TARGETS = ["mem_max", "mem_avg", "cpu_max", "cpu_avg"]
LIMIT = {"mem_max": 60, "mem_avg": 60, "cpu_max": 50, "cpu_avg": 50}
LEBARAN = {"2025-03", "2026-03", "2027-03", "2028-02"}
SERVERS = df.id.unique()
meta = df.groupby("id").first()[["service", "group", "source"]]
GROUP_CODES = {g: i for i, g in enumerate(sorted(df.group.astype(str).unique()))}

def month_str(i):
    p = pd.Period(MONTHS[0], "M") + i
    return str(p)

def feat_row(sid, hist, i):
    """hist: dict var -> list of values indexed by month idx; i: target month idx"""
    m = pd.Period(month_str(i), "M")
    r = {"svc_Redis": int(meta.loc[sid, "service"] == "Redis"), "svc_Kafka": int(meta.loc[sid, "service"] != "Redis"),
         "group": GROUP_CODES[str(meta.loc[sid, "group"])],
         "m_sin": np.sin(2 * np.pi * m.month / 12), "m_cos": np.cos(2 * np.pi * m.month / 12),
         "is_lebaran": int(str(m) in LEBARAN), "is_year_end": int(m.month == 12)}
    if MODE == "with_rps": r["is_harbolnas"] = int(m.month in (11, 12))
    for v in VARS:
        for k in (1, 2, 3):
            r[f"{v}_lag{k}"] = hist[v][i - k]
    return r

# 1. training data
H = {s: {v: df[df.id == s].sort_values("mi")[v].tolist() for v in VARS} for s in SERVERS}
rows = []
for s in SERVERS:
    for i in range(3, NM):
        r = feat_row(s, H[s], i)
        r.update({"id": s, "month": month_str(i), "mi": i, "source": df[(df.id == s) & (df.mi == i)].source.iloc[0]})
        for t in TARGETS: r[f"target_{t}"] = H[s][t][i]
        rows.append(r)
td = pd.DataFrame(rows)
td.to_csv(f"{OUT}/training_data.csv", index=False)
FEATS = [c for c in td.columns if c not in ("id", "month", "mi", "source") and not c.startswith("target_")]

# 2. split by time
TEST_START = MONTHS.index("2026-06")
tr, te = td[td.mi < TEST_START], td[td.mi >= TEST_START]
print(f"Train months: {tr.month.min()}..{tr.month.max()} ({len(tr)} rows) | Test: {te.month.min()}..{te.month.max()} ({len(te)} rows)")

# 3. models
def lin_fit(y, x):
    return np.polyfit(x, y, 1)

def predict_stat(name, t, data_rows, fit_upto):
    out = []
    for _, r in data_rows.iterrows():
        y = np.array(H[r.id][t][:fit_upto]); i = r.mi
        if name == "Naive": out.append(H[r.id][t][i - 1])
        elif name == "LinearTrend":
            a, b = lin_fit(y, np.arange(fit_upto)); out.append(a * i + b)
        elif name == "Holt":
            f = ExponentialSmoothing(y, trend="add").fit()
            out.append(f.fittedvalues[i] if i < fit_upto else f.forecast(i - fit_upto + 1)[-1])
    return np.array(out)

ML = {"Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
      "RandomForest": lambda: RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42),
      GBN: GB}
MODELS = ["Naive", "LinearTrend", "Holt"] + list(ML)

def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)),
            "MAPE": np.mean(np.abs((y - p) / np.where(y == 0, np.nan, y))) * 100, "R2": r2_score(y, p)}

res = []
for t in TARGETS:
    ytr, yte = tr[f"target_{t}"].values, te[f"target_{t}"].values
    for m in MODELS:
        if m in ML:
            mdl = ML[m]().fit(tr[FEATS], ytr); ptr, pte = mdl.predict(tr[FEATS]), mdl.predict(te[FEATS])
        else:
            ptr, pte = predict_stat(m, t, tr, TEST_START), predict_stat(m, t, te, TEST_START)
        for split, y, p in (("train", ytr, ptr), ("test", yte, pte)):
            res.append({"model": m, "target": t, "split": split, **metrics(y, p)})
met = pd.DataFrame(res)
best = met[met.split == "test"].loc[lambda d: d.groupby("target").MAE.idxmin()].set_index("target").model.to_dict()
met["best_by_test_MAE"] = [(r.split == "test") and best[r.target] == r.model for r in met.itertuples()]
met.to_csv(f"{OUT}/metrics.csv", index=False); met.to_excel(f"{OUT}/metrics.xlsx", index=False)
print("\nTest MAE:\n", met[met.split == "test"].pivot(index="model", columns="target", values="MAE").loc[MODELS, TARGETS].round(3))
print("Best:", best)

# metrics table PNG(s) for PowerPoint
for split in ("test", "train"):
    d = met[met.split == split]
    cols = [(t, k) for t in TARGETS for k in ("MAE", "RMSE", "MAPE", "R2")]
    cell = [[f"{d[(d.model == m) & (d.target == t)][k].iloc[0]:.2f}" + ("%" if k == "MAPE" else "") for t, k in cols] for m in MODELS]
    fig, ax = plt.subplots(figsize=(16, 0.5 * len(MODELS) + 1.6)); ax.axis("off")
    hdr = [f"{t}\n{k.replace('R2','R²')}" for t, k in cols]
    tb = ax.table(cellText=cell, rowLabels=MODELS, colLabels=hdr, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.8)
    for (r, c), ce in tb.get_celld().items():
        if r == 0: ce.set_facecolor("#1f3b5c"); ce.get_text().set_color("white"); ce.get_text().set_weight("bold")
        elif c == -1: ce.get_text().set_weight("bold")
        if r > 0 and c >= 0 and split == "test" and best[cols[c][0]] == MODELS[r - 1]: ce.set_facecolor("#d6f0d6")
    ax.set_title(f"Model metrics ({split} set: {'Jun–Jul 2026' if split == 'test' else 'Nov 2025–May 2026'})"
                 + ("  — green = best per target by test MAE" if split == "test" else ""), fontsize=13, weight="bold")
    fig.savefig(f"{OUT}/charts/metrics_table_{split}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# 5.1 model comparison chart
fig, axs = plt.subplots(1, 4, figsize=(18, 4.5))
for ax, t in zip(axs, TARGETS):
    d = met[(met.split == "test") & (met.target == t)].set_index("model").loc[MODELS]
    ax.bar(MODELS, d.MAE, color=["#2a9d8f" if m == best[t] else "#9aa5b1" for m in MODELS])
    ax.set_title(f"{t} — test MAE"); ax.tick_params(axis="x", rotation=45)
    for i, v in enumerate(d.MAE): ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/charts/model_comparison.png", dpi=200); plt.close(fig)

# recursive 24-month forecast (models refit on all data)
HORIZON = 24
full_ml = {(m, t): ML[m]().fit(td[FEATS], td[f"target_{t}"]) for m in ML for t in TARGETS}
x_all = np.arange(NM)
def exog_trend(s, v, i):
    a, b = lin_fit(np.array(H[s][v]), x_all); return a * i + b

def simulate(model_for):  # model_for: target -> model name; returns {sid: {target: [24 values]}}
    out = {}
    for s in SERVERS:
        h = {v: list(H[s][v]) for v in VARS}
        holt = {t: ExponentialSmoothing(np.array(H[s][t]), trend="add").fit().forecast(HORIZON) for t in TARGETS if model_for[t] == "Holt"}
        for i in range(NM, NM + HORIZON):
            fr = pd.DataFrame([feat_row(s, h, i)])[FEATS]
            new = {}
            for t in TARGETS:
                m = model_for[t]
                if m in ML: new[t] = full_ml[(m, t)].predict(fr)[0]
                elif m == "Naive": new[t] = h[t][-1]
                elif m == "LinearTrend": new[t] = exog_trend(s, t, i)
                else: new[t] = holt[t][i - NM]
            for v in VARS: h[v].append(new[v] if v in new else exog_trend(s, v, i))
        out[s] = {t: h[t][NM:] for t in TARGETS}
    return out

FUT = [month_str(i) for i in range(NM, NM + HORIZON)]
def crossing(series, lim):
    for m, v in zip(FUT, series):
        if v >= lim: return m
    return ">24 months"

# 6. runway
sim_best = simulate(best)
rw = [{"id": s, "service": meta.loc[s, "service"], "source_last_month": df[(df.id == s) & (df.mi == NM - 1)].source.iloc[0],
       "target": t, "model": best[t], "limit_pct": LIMIT[t], "last_actual": H[s][t][-1],
       "forecast_+24m": round(sim_best[s][t][-1], 2), "crosses_limit": crossing(sim_best[s][t], LIMIT[t])}
      for s in SERVERS for t in TARGETS]
pd.DataFrame(rw).to_csv(f"{OUT}/runway.csv", index=False)

# 5.2 ML vs trend, busiest Redis mem_avg
red = [s for s in SERVERS if meta.loc[s, "service"] == "Redis"]
bz = max(red, key=lambda s: H[s]["mem_avg"][-1])
mt = met[(met.split == "test") & (met.target == "mem_avg") & met.model.isin(list(ML))]
best_ml = mt.loc[mt.MAE.idxmin(), "model"]
sim_ml = simulate({t: best_ml for t in TARGETS}); sim_tr = simulate({t: "LinearTrend" for t in TARGETS})
xa, xf = np.arange(NM), np.arange(NM - 1, NM + HORIZON)
allm = MONTHS + FUT
fig, ax = plt.subplots(figsize=(14, 6))
sim_idx = [i for i in range(NM) if df[(df.id == bz) & (df.mi == i)].source.iloc[0] == "imaginary"]
if sim_idx:
    ax.axvspan(min(sim_idx) - .5, max(sim_idx) + .5, color="orange", alpha=.15, label="Simulated (imaginary) months")
ax.plot(xa, H[bz]["mem_avg"], "o-", color="black", label="Actual")
res_cross = {}
for name, sim, col in ((f"{best_ml} (best ML)", sim_ml, "#2a9d8f"), ("Linear trend", sim_tr, "#e76f51")):
    y = [H[bz]["mem_avg"][-1]] + list(sim[bz]["mem_avg"])
    ax.plot(xf, y, "--", color=col, label=name)
    c = crossing(sim[bz]["mem_avg"], 60); res_cross[name] = c
    if c != ">24 months":
        ci = allm.index(c); ax.annotate(f"crosses 60%: {c}", (ci, 60), xytext=(ci - 4, 64), color=col,
                                        arrowprops=dict(arrowstyle="->", color=col))
ax.axhline(60, color="red", ls="--", label="60% memory limit")
ax.set_xticks(range(0, len(allm), 2)); ax.set_xticklabels(allm[::2], rotation=45)
ax.set_ylabel("mem_avg (%)"); ax.set_title(f"{bz} mem_avg: actual + 24-month forecast"); ax.legend(loc="upper left")
ax.set_ylim(top=max(70, ax.get_ylim()[1]))
fig.tight_layout(); fig.savefig(f"{OUT}/charts/ml_vs_trend_REDIS.png", dpi=200); plt.close(fig)
print(f"\nBusiest Redis: {bz}; 60% crossing: {res_cross}")

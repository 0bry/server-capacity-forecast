"""Full deliverables run -> outputs_final/ (refuses to overwrite). Feature sets: A = no RPS/TPS, B = with RPS/TPS."""
import os, sys, json, time, warnings, datetime as dt
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing
try:
    from lightgbm import LGBMRegressor
    GBN = "LightGBM"
    def make_gb(): return LGBMRegressor(max_depth=3, n_estimators=100, min_child_samples=5, importance_type="gain", verbose=-1, random_state=42)
    GB_HP = "LGBMRegressor(max_depth=3, n_estimators=100, learning_rate=0.1, min_child_samples=5, random_state=42)"
except ImportError:
    GBN = "GradientBoosting"
    def make_gb(): return GradientBoostingRegressor(max_depth=3, n_estimators=100, random_state=42)
    GB_HP = "sklearn GradientBoostingRegressor(max_depth=3, n_estimators=100, random_state=42)"

OUT = "outputs_final"
if os.path.exists(OUT): sys.exit(f"{OUT} exists - refusing to overwrite")
for d in ("models", "comparison", "data"): os.makedirs(f"{OUT}/{d}")

# ---------------- data ----------------
df = pd.read_csv("IMAGINARY-DUMMY_redis_kafka_2025-08_to_2026-07_full_year.csv").sort_values(["id", "month"]).reset_index(drop=True)
MONTHS = sorted(df.month.unique()); NM = len(MONTHS)
df["mi"] = df.month.map({m: i for i, m in enumerate(MONTHS)})
TARGETS = ["mem_max", "mem_avg", "cpu_max", "cpu_avg"]
TRAFFIC = ["rps", "tps_avg", "tps_max"]
LAGVARS = {"A": TARGETS, "B": TARGETS + TRAFFIC}
FSNAME = {"A": "A (no RPS/TPS)", "B": "B (with RPS/TPS)"}
LIMIT = {"mem_max": 60, "mem_avg": 60, "cpu_max": 50, "cpu_avg": 50}
LEBARAN = {"2025-03", "2026-03", "2027-03", "2028-02"}
SERVERS = list(df.id.unique())
meta = df.groupby("id").first()[["service", "group"]]
GROUP_CODES = {g: i for i, g in enumerate(sorted(df.group.astype(str).unique()))}
H = {s: {v: df[df.id == s].sort_values("mi")[v].tolist() for v in TARGETS + TRAFFIC} for s in SERVERS}
SRC = {(r.id, r.mi): r.source for r in df.itertuples()}
TEST_START = MONTHS.index("2026-06")
def month_str(i): return str(pd.Period(MONTHS[0], "M") + i)

def feat_row(sid, hist, i, fs):
    m = pd.Period(month_str(i), "M")
    r = {"svc_Redis": int(meta.loc[sid, "service"] == "Redis"), "svc_Kafka": int(meta.loc[sid, "service"] != "Redis"),
         "group": GROUP_CODES[str(meta.loc[sid, "group"])],
         "m_sin": np.sin(2 * np.pi * m.month / 12), "m_cos": np.cos(2 * np.pi * m.month / 12),
         "is_lebaran": int(str(m) in LEBARAN), "is_year_end": int(m.month == 12), "is_harbolnas": int(m.month in (11, 12))}
    for v in LAGVARS[fs]:
        for k in (1, 2, 3): r[f"{v}_lag{k}"] = hist[v][i - k]
    return r

TD, FEATS = {}, {}
for fs in "AB":
    rows = []
    for s in SERVERS:
        for i in range(3, NM):
            r = {"id": s, "service": meta.loc[s, "service"], "month": month_str(i), "mi": i, "source": SRC[(s, i)], **feat_row(s, H[s], i, fs)}
            for t in TARGETS: r[f"target_{t}"] = H[s][t][i]
            rows.append(r)
    TD[fs] = pd.DataFrame(rows)
    TD[fs].to_csv(f"{OUT}/data/training_data_{fs}.csv", index=False)
    FEATS[fs] = [c for c in TD[fs].columns if c not in ("id", "service", "month", "mi", "source") and not c.startswith("target_")]

# ---------------- models ----------------
ML = {"Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
      "RandomForest": lambda: RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42),
      GBN: make_gb}
MODELS = ["Naive", "LinearTrend", "Holt"] + list(ML)
HP = {"Naive": "none - prediction = value of the previous month",
      "LinearTrend": "ordinary least-squares straight line on month index, one line per server, fit on that server's raw months up to the end of training",
      "Holt": "statsmodels ExponentialSmoothing(trend='add', seasonal=None), smoothing parameters estimated by maximum likelihood, one model per server",
      "Ridge": "StandardScaler + Ridge(alpha=1.0), pooled over all 12 servers",
      "RandomForest": "RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42), pooled",
      GBN: GB_HP + ", pooled"}
DESC = {"Naive": "Assumes next month looks exactly like this month. It is the 'do nothing' baseline every other model must beat.",
        "LinearTrend": "Draws a straight line through each server's monthly values (least squares) and extends it. The slope is the growth per month.",
        "Holt": "Holt's exponential smoothing: keeps a running level and a running trend for each server, giving more weight to recent months, and extends them.",
        "Ridge": "A linear regression over all servers at once using the last 3 months and calendar flags; a penalty (alpha) shrinks coefficients to avoid over-fitting on few rows.",
        "RandomForest": "Averages 200 shallow decision trees, each trained on a random resample of rows. Robust, but cannot predict values outside the range seen in training.",
        GBN: "Gradient boosting: builds 100 small trees one after another, each correcting the previous ones' errors. Like the forest, it cannot extrapolate beyond training values."}
WARN = {m: set() for m in MODELS}
TIMES = {m: [] for m in MODELS}

def holt_fit(y, model="Holt"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        f = ExponentialSmoothing(np.asarray(y, float), trend="add").fit()
    for x in w: WARN[model].add(f"{x.category.__name__}: {str(x.message)[:160]}")
    return f

def fit_ml(m, X, y):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        mdl = ML[m]().fit(X, y)
    for x in w: WARN[m].add(f"{x.category.__name__}: {str(x.message)[:160]}")
    return mdl

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"MAE": mean_absolute_error(y, p), "RMSE": np.sqrt(mean_squared_error(y, p)),
            "MAPE": np.mean(np.abs((y - p) / np.where(y == 0, np.nan, y))) * 100, "R2": r2_score(y, p)}

# ---------------- 80/20 evaluation ----------------
met_rows, pred_rows, INFO = [], [], {m: {} for m in MODELS}
for fs in "AB":
    d = TD[fs]; tr, te = d[d.mi < TEST_START], d[d.mi >= TEST_START]
    for t in TARGETS:
        ytr, yte = tr[f"target_{t}"].values, te[f"target_{t}"].values
        for m in MODELS:
            t0 = time.time()
            if m in ML:
                mdl = fit_ml(m, tr[FEATS[fs]], ytr)
                ptr, pte = mdl.predict(tr[FEATS[fs]]), mdl.predict(te[FEATS[fs]])
                if m == "Ridge":
                    imp = pd.Series(mdl[-1].coef_, FEATS[fs]); imp = imp.reindex(imp.abs().sort_values(ascending=False).index)
                    INFO[m][(fs, t)] = f"alpha=1.0, intercept={mdl[-1].intercept_:.3f}; top coefficients (standardized inputs): " + ", ".join(f"{k}={v:+.3f}" for k, v in imp.head(8).items())
                else:
                    imp = pd.Series(mdl.feature_importances_, FEATS[fs]); imp = (imp / imp.sum()).sort_values(ascending=False)
                    INFO[m][(fs, t)] = "top feature importances (share): " + ", ".join(f"{k}={v:.3f}" for k, v in imp.head(8).items())
            else:
                def pred(rows):
                    out = []
                    for r in rows.itertuples():
                        y = H[r.id][t][:TEST_START]; i = r.mi
                        if m == "Naive": out.append(H[r.id][t][i - 1])
                        elif m == "LinearTrend": a, b = np.polyfit(np.arange(TEST_START), y, 1); out.append(a * i + b)
                        else:
                            f = HOLT[r.id]; out.append(f.fittedvalues[i] if i < TEST_START else f.forecast(i - TEST_START + 1)[-1])
                    return np.array(out)
                if m == "Holt": HOLT = {s: holt_fit(H[s][t][:TEST_START]) for s in SERVERS}
                ptr, pte = pred(tr), pred(te)
                if m == "LinearTrend":
                    INFO[m][(fs, t)] = "slope per server (pts/month, fit Aug 2025-May 2026): " + ", ".join(f"{s}={np.polyfit(np.arange(TEST_START), H[s][t][:TEST_START], 1)[0]:+.2f}" for s in SERVERS)
                elif m == "Holt":
                    INFO[m][(fs, t)] = "smoothing parameters per server (alpha=level, beta=trend): " + ", ".join(f"{s}: a={HOLT[s].params['smoothing_level']:.2f}, b={HOLT[s].params['smoothing_trend']:.2f}" for s in SERVERS)
                else:
                    INFO[m][(fs, t)] = "no parameters"
            TIMES[m].append((t0, time.time()))
            for split, rows, y, p in (("train", tr, ytr, ptr), ("test", te, yte, pte)):
                met_rows.append({"feature_set": fs, "model": m, "target": t, "split": split, "n_rows": len(y), **metrics(y, p)})
                for r, a, b in zip(rows.itertuples(), y, p):
                    pred_rows.append({"feature_set": fs, "model": m, "target": t, "server": r.id, "service": r.service, "month": r.month,
                                      "actual": a, "predicted": b, "error": a - b, "split": split, "data_source": r.source})
MET, PRED = pd.DataFrame(met_rows), pd.DataFrame(pred_rows)
naive = MET[MET.model == "Naive"].set_index(["feature_set", "target", "split"]).MAE
MET["MASE_vs_naive"] = [r.MAE / naive[(r.feature_set, r.target, r.split)] for r in MET.itertuples()]
MET["pct_improvement_vs_naive"] = (1 - MET.MASE_vs_naive) * 100
MET["model"] = pd.Categorical(MET.model, MODELS, ordered=True)
MET = MET.sort_values(["feature_set", "target", "split", "model"]).reset_index(drop=True)
TEST = MET[MET.split == "test"]
BEST = {(fs, t): TEST[(TEST.feature_set == fs) & (TEST.target == t)].sort_values(["MAE", "model"]).model.iloc[0] for fs in "AB" for t in TARGETS}
MET["best_in_feature_set"] = [r.split == "test" and BEST[(r.feature_set, r.target)] == r.model for r in MET.itertuples()]
OVERALL = {}
for t in TARGETS:
    c = TEST[TEST.target == t].copy(); c["fsr"] = c.feature_set.map({"A": 0, "B": 1})
    r = c.sort_values(["MAE", "fsr", "model"]).iloc[0]; OVERALL[t] = (str(r.model), r.feature_set, r.MAE)

# ---------------- recursive forecasting ----------------
def forecast(m, fs, fit_upto, steps):
    """Fit on data before month index fit_upto; forecast months fit_upto..fit_upto+steps-1 recursively.
    Future RPS/TPS (set B) held flat at the last 3-month average."""
    if m in ML:
        d = TD[fs][TD[fs].mi < fit_upto]
        fits = {t: fit_ml(m, d[FEATS[fs]], d[f"target_{t}"]) for t in TARGETS}
    out = {}
    for s in SERVERS:
        h = {v: list(H[s][v][:fit_upto]) for v in TARGETS + TRAFFIC}
        flat = {v: float(np.mean(H[s][v][fit_upto - 3:fit_upto])) for v in TRAFFIC}
        if m == "Holt": hf = {t: holt_fit(H[s][t][:fit_upto]).forecast(steps) for t in TARGETS}
        if m == "LinearTrend": co = {t: np.polyfit(np.arange(fit_upto), H[s][t][:fit_upto], 1) for t in TARGETS}
        for k, i in enumerate(range(fit_upto, fit_upto + steps)):
            new = {}
            if m in ML:
                fr = pd.DataFrame([feat_row(s, h, i, fs)])[FEATS[fs]]
                new = {t: float(fits[t].predict(fr)[0]) for t in TARGETS}
            for t in TARGETS:
                if m == "Naive": new[t] = h[t][fit_upto - 1]
                elif m == "LinearTrend": new[t] = co[t][0] * i + co[t][1]
                elif m == "Holt": new[t] = float(hf[t][k])
            for t in TARGETS: h[t].append(new[t])
            for v in TRAFFIC: h[v].append(flat[v])
        out[s] = {t: h[t][fit_upto:] for t in TARGETS}
    return out

# walk-forward (rolling origin): forecast origins = first forecast month Mar..Jul 2026, horizons 1-3
wf = []
for fit_upto in range(7, NM):
    steps = min(3, NM - fit_upto)
    for fs in "AB":
        for m in MODELS:
            if fs == "B" and m not in ML:  # statistical models ignore features: reuse A
                continue
            fc = forecast(m, fs, fit_upto, steps)
            for s in SERVERS:
                for t in TARGETS:
                    for k in range(steps):
                        i = fit_upto + k
                        row = {"model": m, "target": t, "origin_last_train_month": month_str(fit_upto - 1), "forecast_month": month_str(i),
                               "horizon": k + 1, "server": s, "actual": H[s][t][i], "predicted": fc[s][t][k]}
                        wf.append({**row, "feature_set": fs})
                        if m not in ML: wf.append({**row, "feature_set": "B"})
WF = pd.DataFrame(wf); WF["abs_error"] = (WF.actual - WF.predicted).abs()
WFS = WF.groupby(["feature_set", "model", "target", "horizon"]).agg(MAE=("abs_error", "mean"), n_forecasts=("abs_error", "size")).reset_index()
WF.to_csv(f"{OUT}/comparison/walk_forward_all_forecasts.csv", index=False)
WFS.to_csv(f"{OUT}/comparison/walk_forward_summary.csv", index=False)

# ---------------- per-model folders ----------------
def panel_grid():
    fig, axs = plt.subplots(2, 2, figsize=(12, 9)); return fig, axs.ravel()

for m in MODELS:
    md = f"{OUT}/models/{m}"; os.makedirs(md)
    MET[MET.model == m].to_csv(f"{md}/metrics.csv", index=False)
    P = PRED[PRED.model == m]; P.to_csv(f"{md}/predictions.csv", index=False)
    for fs in "AB":
        fig, axs = panel_grid()
        for ax, t in zip(axs, TARGETS):
            q = P[(P.feature_set == fs) & (P.target == t)]
            for split, mk, col in (("train", "o", "#4c78a8"), ("test", "^", "#e45756")):
                z = q[q.split == split]; ax.scatter(z.actual, z.predicted, marker=mk, c=col, s=28, alpha=.8, label=split)
            lo, hi = min(q.actual.min(), q.predicted.min()), max(q.actual.max(), q.predicted.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect (45°)"); ax.set_title(t); ax.set_xlabel("actual (%)"); ax.set_ylabel("predicted (%)"); ax.legend(fontsize=8)
        fig.suptitle(f"{m} - predicted vs actual - feature set {FSNAME[fs]}"); fig.tight_layout(); fig.savefig(f"{md}/predicted_vs_actual_{fs}.png", dpi=150); plt.close(fig)
        fig, axs = panel_grid()
        for ax, t in zip(axs, TARGETS):
            q = P[(P.feature_set == fs) & (P.target == t)]
            xs = q.month.map(lambda x: MONTHS.index(x))
            ax.scatter(xs, q.error, c=np.where(q.service == "Redis", "#e45756", "#4c78a8"), s=18, alpha=.7)
            ax.plot(sorted(xs.unique()), q.groupby(xs).error.mean().values, "k-", lw=1.5, label="mean error")
            ax.axhline(0, color="grey", lw=1); ax.axvspan(TEST_START - .5, NM - .5, color="orange", alpha=.15, label="test months")
            ax.set_xticks(range(3, NM)); ax.set_xticklabels(MONTHS[3:], rotation=45, fontsize=8); ax.set_title(f"{t} (red=Redis, blue=Kafka)"); ax.set_ylabel("error = actual - predicted (pts)"); ax.legend(fontsize=8)
        fig.suptitle(f"{m} - residuals per month - feature set {FSNAME[fs]}"); fig.tight_layout(); fig.savefig(f"{md}/residuals_{fs}.png", dpi=150); plt.close(fig)
    fig, axs = panel_grid()
    for ax, t in zip(axs, TARGETS):
        for fs, ls in (("A", "-o"), ("B", "--s")):
            q = WFS[(WFS.model == m) & (WFS.feature_set == fs) & (WFS.target == t)]
            ax.plot(q.horizon, q.MAE, ls, label=FSNAME[fs])
        ax.set_xticks([1, 2, 3]); ax.set_xlabel("months ahead"); ax.set_ylabel("MAE (pts)"); ax.set_title(t); ax.legend(fontsize=8)
    fig.suptitle(f"{m} - walk-forward error by horizon"); fig.tight_layout(); fig.savefig(f"{md}/error_by_horizon.png", dpi=150); plt.close(fig)
    # log
    st, en = min(a for a, _ in TIMES[m]), max(b for _, b in TIMES[m])
    L = [f"MODEL: {m}", f"start: {dt.datetime.fromtimestamp(st):%Y-%m-%d %H:%M:%S}  end: {dt.datetime.fromtimestamp(en):%Y-%m-%d %H:%M:%S}  (80/20 fits; walk-forward refits not timed)",
         f"hyperparameters: {HP[m]}",
         f"train target months: {MONTHS[3]} .. {MONTHS[TEST_START-1]} ({(TD['A'].mi < TEST_START).sum()} rows); test target months: {MONTHS[TEST_START]} .. {MONTHS[-1]} ({(TD['A'].mi >= TEST_START).sum()} rows)",
         "statistical models (Naive/LinearTrend/Holt) use only the server's own series; they ignore the feature sets, so A and B results are identical." if m not in ML else "pooled model: one model per target over all 12 servers.",
         ""]
    for fs in "AB":
        L.append(f"== feature set {FSNAME[fs]} ==")
        if m in ML: L.append(f"features ({len(FEATS[fs])}): {', '.join(FEATS[fs])}")
        for t in TARGETS:
            r = MET[(MET.model == m) & (MET.feature_set == fs) & (MET.target == t)].set_index("split")
            L.append(f"[{t}] {INFO[m][(fs, t)]}")
            L.append(f"   train MAE={r.loc['train','MAE']:.3f}  test MAE={r.loc['test','MAE']:.3f}  test R2={r.loc['test','R2']:.3f}  test MASE_vs_naive={r.loc['test','MASE_vs_naive']:.3f}")
        L.append("")
    L.append("warnings: " + ("\n  " + "\n  ".join(sorted(WARN[m])) if WARN[m] else "none"))
    open(f"{md}/training_log.txt", "w", encoding="utf-8").write("\n".join(L))
    # summary
    T = MET[(MET.model == m) & (MET.split == "test") & (MET.feature_set == "A")].set_index("target")
    Tr = MET[(MET.model == m) & (MET.split == "train") & (MET.feature_set == "A")].set_index("target")
    bt, wt = T.MASE_vs_naive.idxmin(), T.MASE_vs_naive.idxmax()
    gap = (T.MAE / Tr.MAE).round(2)
    wins = [f"{t} ({fs})" for (fs, t), b in BEST.items() if b == m]
    S = [f"# {m}", "", f"- **How it works:** {DESC[m]}",
         f"- **Best target (lowest error vs Naive, set A):** {bt}: test MAE {T.loc[bt,'MAE']:.2f} pts, MASE {T.loc[bt,'MASE_vs_naive']:.2f}.",
         f"- **Worst target:** {wt}: test MAE {T.loc[wt,'MAE']:.2f} pts, MASE {T.loc[wt,'MASE_vs_naive']:.2f}.",
         f"- **Overfitting check (test MAE / train MAE, set A):** " + ", ".join(f"{t} {g}" for t, g in gap.items()) +
         (". Naive has no fitted parameters, so the gap only reflects that test months differ from train months." if m == "Naive" else
          (". Ratios well above 2 mean the model fits training months much better than unseen months (over-fitting)." if gap.max() > 2 else ". No large gap, so no strong over-fitting.")),
         f"- **A vs B (test MAE):** " + ", ".join(f"{t} {MET[(MET.model==m)&(MET.split=='test')&(MET.feature_set=='A')&(MET.target==t)].MAE.iloc[0]:.2f} vs {MET[(MET.model==m)&(MET.split=='test')&(MET.feature_set=='B')&(MET.target==t)].MAE.iloc[0]:.2f}" for t in TARGETS),
         f"- **Best model for:** {', '.join(wins) if wins else 'no target'} (lowest test MAE within a feature set).",
         f"- Walk-forward MAE 1/2/3 months ahead for mem_avg (A): " + " / ".join(f"{v:.2f}" for v in WFS[(WFS.model==m)&(WFS.feature_set=='A')&(WFS.target=='mem_avg')].MAE)]
    open(f"{md}/summary.md", "w", encoding="utf-8").write("\n".join(S) + "\n")

# ---------------- comparison ----------------
C = f"{OUT}/comparison"
with pd.ExcelWriter(f"{C}/metrics_all_models.xlsx") as xw:
    MET.to_excel(xw, sheet_name="all_metrics_long", index=False)
    for fs in "AB":
        for split in ("test", "train"):
            p = MET[(MET.feature_set == fs) & (MET.split == split)].pivot_table(index="model", columns="target", values=["MAE", "RMSE", "MAPE", "R2", "MASE_vs_naive"], observed=True)
            p.swaplevel(axis=1)[[(t, k) for t in TARGETS for k in ("MAE", "RMSE", "MAPE", "R2", "MASE_vs_naive")]].round(3).to_excel(xw, sheet_name=f"{fs}_{split}")
    WFS.to_excel(xw, sheet_name="walk_forward", index=False)

KS = ("MAE", "RMSE", "MAPE", "R2", "MASE_vs_naive")
for fs in "AB":
    for split in ("test", "train"):
        d = MET[(MET.feature_set == fs) & (MET.split == split)]
        cols = [(t, k) for t in TARGETS for k in KS]
        cell = [[f"{d[(d.model == m) & (d.target == t)][k].iloc[0]:.2f}" + ("%" if k == "MAPE" else "") for t, k in cols] for m in MODELS]
        fig, ax = plt.subplots(figsize=(20, 0.5 * len(MODELS) + 1.8)); ax.axis("off")
        tb = ax.table(cellText=cell, rowLabels=MODELS, colLabels=[f"{t}\n{k.replace('R2','R²').replace('MASE_vs_naive','MASE')}" for t, k in cols], loc="center", cellLoc="center")
        tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.9)
        for (r, c), ce in tb.get_celld().items():
            if r == 0: ce.set_facecolor("#1f3b5c"); ce.get_text().set_color("white"); ce.get_text().set_weight("bold")
            elif c == -1: ce.get_text().set_weight("bold")
            if r > 0 and c >= 0 and split == "test" and BEST[(fs, cols[c][0])] == MODELS[r - 1]: ce.set_facecolor("#d6f0d6")
            if r >= 0 and c >= 0 and (c // len(KS)) % 2 == 1 and ce.get_facecolor()[:3] == (1, 1, 1): ce.set_facecolor("#f3f5f8")
        per = "Jun-Jul 2026, real data" if split == "test" else "Nov 2025-May 2026 (Nov simulated)"
        ax.set_title(f"Model metrics - {split} set ({per}) - feature set {FSNAME[fs]}" + ("\ngreen = best model per target by test MAE; MASE < 1 = better than Naive" if split == "test" else ""), fontsize=13, weight="bold")
        fig.savefig(f"{C}/metrics_table_{split}_{fs}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

fig, axs = plt.subplots(1, 4, figsize=(20, 5)); x = np.arange(len(MODELS))
for ax, t in zip(axs, TARGETS):
    for k, (fs, col) in enumerate((("A", "#4c78a8"), ("B", "#f58518"))):
        v = TEST[(TEST.feature_set == fs) & (TEST.target == t)].set_index("model").loc[MODELS].MAE
        bars = ax.bar(x + (k - .5) * .4, v, .4, color=col, label=FSNAME[fs])
        for xi, vi in zip(x + (k - .5) * .4, v): ax.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(MODELS, rotation=45, ha="right"); ax.set_title(f"{t} - test MAE (lower = better)"); ax.set_ylabel("MAE (pts)")
axs[0].legend(); fig.tight_layout(); fig.savefig(f"{C}/model_comparison.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 4, figsize=(20, 5))
for ax, t in zip(axs, TARGETS):
    for m in MODELS:
        for fs, ls in (("A", "-o"), ("B", "--x")):
            if fs == "B" and m not in ML: continue
            q = WFS[(WFS.model == m) & (WFS.feature_set == fs) & (WFS.target == t)]
            ax.plot(q.horizon, q.MAE, ls, label=f"{m}" + (f" {fs}" if m in ML else ""))
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("months ahead"); ax.set_title(f"{t} - walk-forward MAE"); ax.set_ylabel("MAE (pts)")
axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{C}/walk_forward_error_by_horizon.png", dpi=200); plt.close(fig)

# forecasts for runway
FUT = [month_str(i) for i in range(NM, NM + 24)]
trend24 = forecast("LinearTrend", "A", NM, 24)
best24 = {t: forecast(OVERALL[t][0], OVERALL[t][1], NM, 24) for t in TARGETS}
def cross(series, lim):
    for k, v in enumerate(series):
        if v >= lim: return FUT[k], k + 1
    return ">24 months", None
def status(n): return "GREEN" if n is None or n > 12 else ("YELLOW" if n > 6 else "RED")
RW = []
for s in SERVERS:
    for t in TARGETS:
        ct, nt = cross(trend24[s][t], LIMIT[t]); cb, nb = cross(best24[t][s][t], LIMIT[t])
        n = min([x for x in (nt, nb) if x is not None], default=None)
        RW.append({"server": s, "service": meta.loc[s, "service"], "metric": t, "limit_pct": LIMIT[t], "last_actual_jul2026": H[s][t][-1],
                   "trend_slope_pts_per_month": round(np.polyfit(np.arange(NM), H[s][t], 1)[0], 3),
                   "trend_crossing": ct, "trend_months_to_limit": nt, "best_model": f"{OVERALL[t][0]} ({OVERALL[t][1]})",
                   "best_model_crossing": cb, "best_model_months_to_limit": nb, "status": status(n)})
RWD = pd.DataFrame(RW); RWD.to_csv(f"{C}/runway.csv", index=False)
COL = {"RED": "#e45756", "YELLOW": "#f2cf5b", "GREEN": "#7bc87f"}
fig, ax = plt.subplots(figsize=(13, 7.5))
for yi, s in enumerate(SERVERS):
    for xi, t in enumerate(TARGETS):
        r = RWD[(RWD.server == s) & (RWD.metric == t)].iloc[0]
        ax.add_patch(plt.Rectangle((xi, yi), 1, 1, color=COL[r.status], ec="white", lw=2))
        ax.text(xi + .5, yi + .5, f"now {r.last_actual_jul2026:.1f}%\ntrend: {r.trend_crossing}\nbest: {r.best_model_crossing}", ha="center", va="center", fontsize=8)
ax.set_xlim(0, 4); ax.set_ylim(len(SERVERS), 0)
ax.set_xticks(np.arange(4) + .5); ax.set_xticklabels([f"{t}\n(limit {LIMIT[t]}%)" for t in TARGETS]); ax.xaxis.tick_top()
ax.set_yticks(np.arange(len(SERVERS)) + .5); ax.set_yticklabels(SERVERS)
ax.legend(handles=[Patch(color=COL[k], label=l) for k, l in (("RED", "RED: limit in <= 6 months"), ("YELLOW", "YELLOW: 7-12 months"), ("GREEN", "GREEN: > 12 months"))], loc="upper center", bbox_to_anchor=(.5, -.01), ncol=3)
ax.set_title("Capacity runway board (forecast from Jul 2026, 24 months; earliest of trend and best model)", pad=40)
fig.tight_layout(); fig.savefig(f"{C}/runway_board.png", dpi=200); plt.close(fig)

# ML vs trend, busiest Redis
red = [s for s in SERVERS if meta.loc[s, "service"] == "Redis"]
bz = max(red, key=lambda s: H[s]["mem_avg"][-1])
mlc = TEST[(TEST.target == "mem_avg") & TEST.model.isin(list(ML))].copy(); mlc["fsr"] = mlc.feature_set.map({"A": 0, "B": 1})
bml = mlc.sort_values(["MAE", "fsr"]).iloc[0]; BML = (str(bml.model), bml.feature_set, bml.MAE)
ml6 = forecast(BML[0], BML[1], NM, 6)
allm = MONTHS + FUT
fig, ax = plt.subplots(figsize=(14, 6.5))
sim = [i for i in range(NM) if SRC[(bz, i)] == "imaginary"]
ax.axvspan(min(sim) - .5, max(sim) + .5, color="orange", alpha=.18, label="simulated months (Aug-Nov 2025)")
ax.plot(range(NM), H[bz]["mem_avg"], "o-", color="black", label="actual")
ax.plot(range(NM - 1, NM + 24), [H[bz]["mem_avg"][-1]] + trend24[bz]["mem_avg"], "--", color="#e45756", label="linear trend (24 months)")
ax.plot(range(NM - 1, NM + 6), [H[bz]["mem_avg"][-1]] + ml6[bz]["mem_avg"], "-", color="#2a9d8f", lw=2.5, label=f"{BML[0]} set {BML[1]} - best ML (6 months only)")
ax.axhline(60, color="red", ls=":", lw=2, label="60% memory limit")
ct, _ = cross(trend24[bz]["mem_avg"], 60)
if ct != ">24 months":
    ci = allm.index(ct); ax.annotate(f"trend crosses 60%: {ct}", (ci, 60), xytext=(ci - 9, 66), color="#e45756", fontsize=11, arrowprops=dict(arrowstyle="->", color="#e45756"))
ax.set_xticks(range(0, len(allm), 2)); ax.set_xticklabels(allm[::2], rotation=45); ax.set_ylim(0, 75)
ax.set_ylabel("memory avg (%)"); ax.set_title(f"{bz} (busiest Redis) - memory avg: actual and forecast"); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(f"{C}/ml_vs_trend_REDIS.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6))
ax.axvspan(-.5, 3.5, color="orange", alpha=.15, label="simulated months")
for s in SERVERS:
    ax.plot(MONTHS, H[s]["mem_avg"], "o-", ms=3, color="#e45756" if meta.loc[s, "service"] == "Redis" else "#4c78a8", alpha=.85)
    ax.text(NM - .9, H[s]["mem_avg"][-1], s, fontsize=7, va="center")
ax.legend(handles=[Patch(color="#e45756", label="Redis"), Patch(color="#4c78a8", label="Kafka Broker"), Patch(color="orange", alpha=.3, label="simulated months")], loc="upper left")
ax.set_ylabel("memory avg (%)"); ax.set_title("Memory avg per server, Aug 2025 - Jul 2026"); ax.tick_params(axis="x", rotation=45); ax.set_xlim(-.5, NM + .5)
fig.tight_layout(); fig.savefig(f"{C}/redis_vs_kafka_memory.png", dpi=200); plt.close(fig)

# ---------------- facts for the report ----------------
real = [i for i in range(NM) if MONTHS[i] >= "2025-12"]
redis_mem = np.mean([H[s]["mem_avg"] for s in red], axis=0)
kafka = [s for s in SERVERS if s not in red]
F = {"lgbm_or_xgb": GBN, "best_per_feature_set": {f"{fs}|{t}": [BEST[(fs, t)], float(TEST[(TEST.feature_set == fs) & (TEST.target == t) & (TEST.model == BEST[(fs, t)])].MAE.iloc[0])] for fs in "AB" for t in TARGETS},
     "overall_best": {t: list(OVERALL[t]) for t in TARGETS}, "best_ml_mem_avg": list(BML), "busiest_redis": bz,
     "busiest_redis_mem_avg_jul": H[bz]["mem_avg"][-1], "busiest_redis_trend_cross": ct,
     "redis_slope_mem_avg_all12": {s: round(np.polyfit(range(NM), H[s]["mem_avg"], 1)[0], 2) for s in red},
     "redis_slope_mem_avg_real8": {s: round(np.polyfit(real, [H[s]["mem_avg"][i] for i in real], 1)[0], 2) for s in red},
     "kafka_slope_mem_avg_all12": {s: round(np.polyfit(range(NM), H[s]["mem_avg"], 1)[0], 2) for s in kafka},
     "redis_mem_avg_jul_mean": float(np.mean([H[s]["mem_avg"][-1] for s in red])),
     "cpu_avg_max_seen": float(df.cpu_avg.max()), "cpu_max_max_seen": float(df.cpu_max.max()),
     "cpu_max_max_redis_jul": float(df[(df.mi == NM - 1) & (df.service == "Redis")].cpu_max.max()),
     "corr_rps_vs_redis_mem_avg": float(np.corrcoef(H[red[0]]["rps"], redis_mem)[0, 1]),
     "corr_rps_vs_redis_mem_avg_real": float(np.corrcoef([H[red[0]]["rps"][i] for i in real], redis_mem[real])[0, 1]),
     "corr_tps_avg_vs_redis_mem_avg": float(np.corrcoef(H[red[0]]["tps_avg"], redis_mem)[0, 1]),
     "runway_status_counts": RWD.status.value_counts().to_dict(),
     "runway_non_green": RWD[RWD.status != "GREEN"][["server", "metric", "trend_crossing", "best_model_crossing", "status"]].to_dict("records"),
     "trend_crossings": RWD[RWD.trend_crossing != ">24 months"][["server", "metric", "trend_crossing"]].to_dict("records"),
     "best_crossings": RWD[RWD.best_model_crossing != ">24 months"][["server", "metric", "best_model_crossing"]].to_dict("records"),
     "warnings": {m: sorted(WARN[m]) for m in MODELS}}
json.dump(F, open(f"{C}/report_facts.json", "w"), indent=1, default=str)
print(TEST.pivot_table(index="model", columns=["target", "feature_set"], values="MAE", observed=True).round(3).to_string())
print(TEST.pivot_table(index="model", columns=["target", "feature_set"], values="MASE_vs_naive", observed=True).round(2).to_string())
print(WFS[WFS.feature_set == "A"].pivot_table(index="model", columns=["target", "horizon"], values="MAE", observed=True).round(2).to_string())
print(json.dumps({k: v for k, v in F.items() if k != "warnings"}, indent=0, default=str))

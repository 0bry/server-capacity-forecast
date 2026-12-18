"""Builds outputs_final/02_mid_review_report.md and .docx from outputs_final results (refuses to overwrite)."""
import os, re, sys, json
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor

O = "outputs_final"
MD, DX = f"{O}/02_mid_review_report.md", f"{O}/02_mid_review_report.docx"
for p in (MD, DX):
    if os.path.exists(p): sys.exit(f"{p} exists - refusing to overwrite")
M = pd.concat([pd.read_csv(f"{O}/models/{m}/metrics.csv") for m in ["Naive", "LinearTrend", "Holt", "Ridge", "RandomForest", "LightGBM"]])
W = pd.read_csv(f"{O}/comparison/walk_forward_summary.csv")
F = json.load(open(f"{O}/comparison/report_facts.json"))
T = ["mem_max", "mem_avg", "cpu_max", "cpu_avg"]; MODELS = ["Naive", "LinearTrend", "Holt", "Ridge", "RandomForest", "LightGBM"]
te = M[M.split == "test"]

def g(fs, m, t, k): return te[(te.feature_set == fs) & (te.model == m) & (te.target == t)][k].iloc[0]

ab = "| Model | " + " | ".join(f"{t} A | {t} B" for t in T) + " |\n|---|" + "---|" * 8 + "\n"
for m in MODELS:
    cells = []
    for t in T:
        for fs in "AB":
            v = f"{g(fs, m, t, 'MAE'):.2f}"
            cells.append(f"**{v}**" if F["best_per_feature_set"][f"{fs}|{t}"][0] == m else v)
    ab += f"| {m} | " + " | ".join(cells) + " |\n"

best = "| Target | Best model (set) | MAE | RMSE | MAPE | R² | MASE vs Naive | Improvement vs Naive |\n|---|---|---|---|---|---|---|---|\n"
for t in T:
    m, fs, _ = F["overall_best"][t]
    best += f"| {t} | {m} ({fs}) | {g(fs,m,t,'MAE'):.2f} | {g(fs,m,t,'RMSE'):.2f} | {g(fs,m,t,'MAPE'):.1f}% | {g(fs,m,t,'R2'):.2f} | {g(fs,m,t,'MASE_vs_naive'):.2f} | {g(fs,m,t,'pct_improvement_vs_naive'):+.0f}% |\n"

def wf(m, t, fs="A"): return " / ".join(f"{v:.2f}" for v in W[(W.model == m) & (W.feature_set == fs) & (W.target == t)].MAE)
rs = F["redis_slope_mem_avg_all12"]; ks = F["kafka_slope_mem_avg_all12"]
tr_gap = M[(M.feature_set == "A") & (M.target == "mem_avg")].pivot_table(index="model", columns="split", values="MAE")

text = f"""# LM server capacity forecasting: mid-review report

*Prepared 17 Dec 2026. Pilot on 12 servers (6 Redis, 6 Kafka Broker), Aug 2025 – Jul 2026. Supporting files: `outputs_final/README.md`.*

## 1. The problem
LM runs on about 220 servers. Today the monthly health check looks **backward**: it reports last month's CPU and memory. It does not say which servers will run out of headroom, or when. So capacity is added only after a server is already under pressure.

## 2. The goal
Forecast, for every server, **when** CPU or memory will cross its limit. The working limits are CPU 50% and memory 60%; both are still to be confirmed. The result is a runway: "this server has N months left". This pilot tests the method on 12 servers before scaling to all 220.

## 3. The data: what is real and what is simulated
- **Server CPU and memory:** Dec 2025 – Jul 2026 are **real** (8 months). Aug – Nov 2025 are **simulated** to get a full year; the charts shade them orange.
- **Disk usage:** real for Dec 2025 and Mar – May 2026 only. The other months are simulated or filled in, so disk is **not** used as a model input.
- **Traffic:** RPS (requests per second) is **real** for all 12 months. TPS (transactions per second) is real for Aug – Dec 2025 and simulated from Jan 2026. Both are **whole-application** numbers, the same for every server. There is no per-server traffic.
- **Missing:** per-server RPS/TPS, confirmed alert thresholds, history longer than 12 months, and the other ~208 servers.

## 4. Inputs: how one training row is built
Each row answers: "given the last 3 months, what will this server look like next month?"
Example for **REDIS-05**, predicting **June 2026** memory avg:

| Input | Value |
|---|---|
| memory avg, 3 / 2 / 1 months before (Mar, Apr, May 2026) | 29.2% / 30.8% / 33.3% |
| memory max, CPU avg, CPU max: same 3 months | (also included) |
| service = Redis, group = 2 | categories |
| calendar of the target month: month of year, Lebaran (Mar 2026), year-end (Dec), Harbolnas (Nov–Dec) | flags |
| *(set B only)* whole-app RPS, TPS avg, TPS max for the same 3 months | traffic |
| **Answer the model must learn** | **June memory avg = 34.7%** |

12 servers × 9 target months (Nov 2025 – Jul 2026) give **108 rows**. We predict four things: memory max, memory avg, CPU max and CPU avg.
We compare two input sets: **A = server history + calendar only** and **B = A + RPS/TPS**. In forecasts, future RPS/TPS are held flat at their last 3-month average.

## 5. Models and why
| Model | In one sentence |
|---|---|
| Naive | Next month = this month. The baseline that every other model must beat. |
| Linear trend | A straight line through each server's months, extended forward. |
| Holt (exponential smoothing) | Like the trend, but it can adapt when growth speeds up or slows down. |
| Ridge regression | A linear formula over all servers using the last 3 months and calendar flags. |
| Random Forest | Averages 200 small decision trees. |
| {F['lgbm_or_xgb']} | Boosted trees, each one correcting the last. ({F['lgbm_or_xgb']} ran; XGBoost was not installed.) |

`01_model_selection_reasons.md` gives the reasons and sources for each model, and why deep learning is not used. In short, ≈108 rows is far too few for a neural network.

## 6. Train/test method: 80/20 by time
- **Train:** target months Nov 2025 – May 2026 (84 rows). **Test:** Jun – Jul 2026 (24 rows, all real data).
- The split is by **time**, not random. In real use we always predict the future from the past. A random split would let the model "peek" at July while predicting June and would make results look better than they are.
- Two test months is a small test, so we added a **walk-forward check**. We repeatedly train up to a month, forecast 1–3 months ahead, move forward one month and repeat, using 5 starting points (Feb – Jun 2026).

## 7. Results
**How to read the metrics:**
- **MAE:** the average miss. MAE 0.75 means the forecast was off by 0.75 percentage points on average.
- **RMSE:** like MAE, but large misses count extra, so a high RMSE means occasional big misses.
- **MAPE:** the average miss as a percentage of the actual value.
- **R²:** how much of the difference between servers and months the model explains. 1 is perfect; 0 or below is no better than guessing the average.
- **MASE vs Naive:** the model's MAE divided by the Naive model's MAE. Below 1 beats "no change"; 0.61 means 39% smaller errors.

**Best model per target (test months Jun – Jul 2026):**

{best}
**Test MAE for every model, set A (no RPS/TPS) vs set B (with RPS/TPS).** Lower is better; bold marks the best in each column.

{ab}
![Test MAE per model, A vs B](comparison/model_comparison.png)

**What this shows:**
- **Memory:** the simple methods win. For memory avg, Holt and the linear trend tie at MAE 0.75. In this data, Holt's fitted smoothing weights came out as 0, so it became a straight line, the same as the trend. For memory max, Naive wins (0.85) because the two test months were almost flat.
- **CPU:** Ridge with set A is best: CPU max MAE {g('A','Ridge','cpu_max','MAE'):.2f} (MASE {g('A','Ridge','cpu_max','MASE_vs_naive'):.2f}) and CPU avg {g('A','Ridge','cpu_avg','MAE'):.2f} (MASE {g('A','Ridge','cpu_avg','MASE_vs_naive'):.2f}). CPU max jumps around a lot from month to month (R² near 0 for every model), so even the best model misses by about 4 points.
- **A vs B:** adding RPS/TPS did **not** help. It made Ridge clearly worse for CPU max ({g('A','Ridge','cpu_max','MAE'):.2f} → {g('B','Ridge','cpu_max','MAE'):.2f}) and memory max ({g('A','Ridge','mem_max','MAE'):.2f} → {g('B','Ridge','mem_max','MAE'):.2f}). The tree models changed only slightly. Whole-app traffic says little about any single server.
- **Over-fitting:** the tree models fit the training months far better than unseen months. On memory avg, {F['lgbm_or_xgb']}'s train MAE was {tr_gap.loc['LightGBM','train']:.2f} but its test MAE was {tr_gap.loc['LightGBM','test']:.2f}. With 84 rows they memorise the training data.

![Ridge (set A): predicted vs actual](models/Ridge/predicted_vs_actual_A.png)

**Error grows with the forecast horizon** (walk-forward MAE at 1 / 2 / 3 months ahead, set A, memory avg): Linear trend {wf('LinearTrend','mem_avg')}, Ridge {wf('Ridge','mem_avg')}, Naive {wf('Naive','mem_avg')}. The trend loses accuracy most slowly. Ridge and Naive lose it fast because they repeat or damp the last value.

![Walk-forward error by horizon](comparison/walk_forward_error_by_horizon.png)

## 8. What is a "trend"?
A trend is a **straight line drawn through a server's monthly values** so that the line is as close as possible to all the points (least-squares regression on time). The **slope** is the growth per month. For example, REDIS-05 memory avg grows **+{rs['REDIS-05']:.2f} percentage points per month**. Extending the line answers "if growth continues like this, when do we reach 60%?" For REDIS-05 the answer is around **{F['busiest_redis_trend_cross']}**.

![Busiest Redis: trend vs ML forecast](comparison/ml_vs_trend_REDIS.png)

## 9. Findings (checked against the results)
- **Redis memory is growing steadily:** +{min(rs.values()):.1f} to +{max(rs.values()):.1f} points per month. Four of the six Redis servers grow at +1.7 to +1.8 per month (REDIS-03 and -06 are slower). Using only the 8 real months gives almost the same slopes ({min(F['redis_slope_mem_avg_real8'].values()):.2f} – {max(F['redis_slope_mem_avg_real8'].values()):.2f}). Redis memory avg is about {F['redis_mem_avg_jul_mean']:.0f}% now (Jul 2026).
- **Busiest Redis (REDIS-05, {F['busiest_redis_mem_avg_jul']:.1f}% now):** the trend crosses 60% around **{F['busiest_redis_trend_cross']}**. REDIS-01, -02 and -04 cross at the same time; REDIS-06 around Apr 2028 and REDIS-03 around Jul 2028.
- **Kafka memory is close to flat:** +{min(ks.values()):.2f} to +{max(ks.values()):.2f} points per month, 14–31% now. No Kafka server reaches 60% within 24 months.
- **CPU is low:** CPU avg never went above {F['cpu_avg_max_seen']:.0f}%. CPU max peaked at {F['cpu_max_max_seen']:.0f}% in a single month (it spikes, so treat it as a warning signal). On the straight-line trend, three Redis servers' CPU max would reach 50% around Feb – Mar 2028.
- **RPS is barely linked to Redis memory:** over the 8 real months the correlation is {F['corr_rps_vs_redis_mem_avg_real']:.2f}, essentially zero. Over all 12 months it is {F['corr_rps_vs_redis_mem_avg']:.2f}, only because RPS fell while memory rose. TPS rises together with memory ({F['corr_tps_avg_vs_redis_mem_avg']:.2f}), but TPS has been simulated since Jan 2026, so this cannot be trusted yet. This matches set B not improving the models.
- **Runway today:** all 48 server-metric pairs are **GREEN** (more than 12 months left). The first expected limit is Redis memory around Sep 2027, about 14 months away. It will turn YELLOW (12 months or less left) around Sep 2026 if growth continues.

![Runway board](comparison/runway_board.png)

![Memory per server](comparison/redis_vs_kafka_memory.png)

## 10. Limitations
- Only **8 real months**; Aug – Nov 2025 are simulated and influence both training and trends.
- The test covers only **2 months**. The walk-forward check helps, but the results are still indicative, not proven.
- **Recursive forecasts** feed predictions back in as inputs, so errors add up; accuracy falls with every month ahead.
- **Ridge and the tree models flatten long-range forecasts.** The tree models cannot predict values above those seen in training. For runway beyond about 6 months, the trend line is the more honest tool, read as an "if nothing changes" scenario.
- No per-server traffic; thresholds (50% / 60%) not yet confirmed; disk data incomplete.

## 11. Next 3 months
1. Extend to **all ~220 servers**.
2. Collect **3 years of history** so seasonality (Lebaran, Harbolnas, year-end) can be learned instead of only flagged.
3. Collect **per-drive disk** usage and, where possible, per-server traffic.
4. Build a proper **traffic (RPS/TPS) forecast model** instead of holding traffic flat.
5. Deliver a **monthly runway dashboard** (RED / YELLOW / GREEN) that refreshes automatically, with confirmed thresholds.
"""
open(MD, "w", encoding="utf-8").write(text)

# ---- markdown -> docx (headings, paragraphs, bullets, numbered, tables, images, bold/italic/code) ----
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
def runs(par, s):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", s):
        if not part: continue
        if part.startswith("**"): r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*"): r = par.add_run(part[1:-1]); r.italic = True
        elif part.startswith("`"): r = par.add_run(part[1:-1]); r.font.name = "Consolas"
        else: par.add_run(part)
lines = text.split("\n"); i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("# "): doc.add_heading(ln[2:], 0)
    elif ln.startswith("## "): doc.add_heading(ln[3:], 1)
    elif ln.startswith("!["):
        cap, path = re.match(r"!\[(.*)\]\((.*)\)", ln).groups()
        doc.add_picture(f"{O}/{path}", width=Inches(6.3)); c = doc.add_paragraph(); r = c.add_run(cap); r.italic = True; r.font.size = Pt(9)
    elif ln.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            if not re.match(r"^\|[-| ]+\|$", lines[i]): rows.append([c.strip() for c in lines[i].strip("|").split("|")])
            i += 1
        tb = doc.add_table(rows=len(rows), cols=len(rows[0])); tb.style = "Light Grid Accent 1"
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                cell = tb.cell(ri, ci); cell.text = ""; p = cell.paragraphs[0]; runs(p, val)
                for r in p.runs: r.font.size = Pt(8.5); r.bold = r.bold or ri == 0
        doc.add_paragraph(); continue
    elif ln.startswith("- "): runs(doc.add_paragraph(style="List Bullet"), ln[2:])
    elif re.match(r"^\d+\. ", ln): runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", ln))
    elif ln.strip(): runs(doc.add_paragraph(), ln)
    i += 1
doc.save(DX)
print("ok", MD, DX)

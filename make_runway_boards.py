"""Trend-only and naive-only runway boards -> outputs_runway_boards/ (refuses to overwrite)."""
import os, sys
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
OUT = "outputs_runway_boards"
if os.path.exists(OUT): sys.exit(f"{OUT} exists - refusing to overwrite")
os.makedirs(OUT)
R = pd.read_csv("outputs_final/comparison/runway.csv")
T = ["mem_max", "mem_avg", "cpu_max", "cpu_avg"]; S = list(dict.fromkeys(R.server))
COL = {"RED": "#e45756", "YELLOW": "#f2cf5b", "GREEN": "#7bc87f"}
def status(n): return "GREEN" if pd.isna(n) or n > 12 else ("YELLOW" if n > 6 else "RED")
# naive: forecast = last value forever -> crosses only if already at/over limit
R["naive_crossing"] = ["2026-08" if r.last_actual_jul2026 >= r.limit_pct else ">24 months" for r in R.itertuples()]
R["naive_months_to_limit"] = [1 if r.last_actual_jul2026 >= r.limit_pct else None for r in R.itertuples()]
R["trend_status"] = R.trend_months_to_limit.map(status); R["naive_status"] = R.naive_months_to_limit.map(status)
R[["server", "service", "metric", "limit_pct", "last_actual_jul2026", "trend_slope_pts_per_month", "trend_crossing", "trend_months_to_limit", "trend_status",
   "naive_crossing", "naive_months_to_limit", "naive_status"]].to_csv(f"{OUT}/runway_trend_vs_naive.csv", index=False)
for name, cc, sc, sub in (("trend", "trend_crossing", "trend_status", "Linear trend only (straight line per server, extended 24 months)"),
                          ("naive", "naive_crossing", "naive_status", "Naive only (next month = this month; can only flag servers already over the limit)")):
    fig, ax = plt.subplots(figsize=(13, 7.5))
    for yi, s in enumerate(S):
        for xi, t in enumerate(T):
            r = R[(R.server == s) & (R.metric == t)].iloc[0]
            ax.add_patch(plt.Rectangle((xi, yi), 1, 1, color=COL[r[sc]], ec="white", lw=2))
            extra = f"\nslope {r.trend_slope_pts_per_month:+.2f} pts/mo" if name == "trend" else ""
            ax.text(xi + .5, yi + .5, f"now {r.last_actual_jul2026:.1f}%\ncrosses: {r[cc]}{extra}", ha="center", va="center", fontsize=8)
    ax.set_xlim(0, 4); ax.set_ylim(len(S), 0)
    ax.set_xticks([i + .5 for i in range(4)]); ax.set_xticklabels([f"{t}\n(limit {R[R.metric == t].limit_pct.iloc[0]}%)" for t in T]); ax.xaxis.tick_top()
    ax.set_yticks([i + .5 for i in range(len(S))]); ax.set_yticklabels(S)
    ax.legend(handles=[Patch(color=COL[k], label=l) for k, l in (("RED", "RED: limit in <= 6 months"), ("YELLOW", "YELLOW: 7-12 months"), ("GREEN", "GREEN: > 12 months"))], loc="upper center", bbox_to_anchor=(.5, -.01), ncol=3)
    ax.set_title(f"Capacity runway board - {sub}\nforecast from Jul 2026, 24 months", pad=40)
    fig.tight_layout(); fig.savefig(f"{OUT}/runway_board_{name}.png", dpi=200); plt.close(fig)
print(R.groupby(["trend_status"]).size(), R.groupby("naive_status").size())

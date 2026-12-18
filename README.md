# Server Capacity Forecast

Forecasts **when servers will hit their CPU and memory limits**, so capacity can be added before there is a problem instead of after.

This pilot covers 12 servers of the LM platform (6 Redis, 6 Kafka Broker) over 12 months (Aug 2025 – Jul 2026). It compares six forecasting methods, from "next month = this month" up to gradient boosting, and turns the best forecasts into a RED / YELLOW / GREEN **runway board**.

![Busiest Redis server: actual memory, straight-line trend, best ML forecast and the 60% limit](outputs_final/comparison/ml_vs_trend_REDIS.png)

## Key findings
- **Redis memory grows steadily**, by about +1.2 to +1.8 percentage points per month. Four Redis servers (about 36% now) reach the **60% memory limit around Sep 2027**, about 14 months after the last data month (Jul 2026).
- **Kafka memory is close to flat** (under +0.6 pts/month). No Kafka server reaches a limit within 24 months.
- **CPU is low today:** CPU avg stays at or below 11%. CPU max spikes up to 47% in a single month.
- **Simple beats complex for memory.** A straight-line trend (or Holt smoothing) forecasts memory as well as or better than the ML models. For CPU, Ridge regression is best (39% lower error than the naive baseline on CPU max).
- **App-wide traffic (RPS/TPS) did not improve any model.** It is one number for the whole app, and most of the TPS values are simulated, so per-server traffic is needed.

![Memory avg per server, Redis vs Kafka](outputs_final/comparison/redis_vs_kafka_memory.png)

## Data
One CSV: one row per server per month, with CPU (min/avg/max), memory (min/avg/max), disk % full, and whole-app RPS/TPS.

| Data | Real | Simulated |
|---|---|---|
| Server CPU & memory | Dec 2025 – Jul 2026 | Aug – Nov 2025 |
| RPS (whole app) | all 12 months | – |
| TPS (whole app) | Aug – Dec 2025 | Jan – Jul 2026 |
| Disk % full | 4 months | rest (so not used as an input) |

**The raw data file is not included in this repository.** See [HOW_TO_RUN.txt](HOW_TO_RUN.txt) for where to place it.

## Method
- **Training rows:** for each server and target month, the last 3 months of CPU avg/max and memory avg/max, plus service, group and target-month calendar flags (month of year, Lebaran, year-end, Harbolnas). This gives 108 rows (12 servers × 9 months).
- **Feature sets:**
  - **A:** server history + calendar.
  - **B:** A + whole-app RPS/TPS. Future traffic is held flat at its last 3-month average.
- **Targets:** `mem_max`, `mem_avg`, `cpu_max`, `cpu_avg`. Limits: memory 60%, CPU 50%.
- **Split (80/20 by time, never random):** train on target months Nov 2025 – May 2026 (84 rows), test on Jun – Jul 2026 (24 rows, all real).
- **Robustness:** a walk-forward (rolling-origin) check forecasts 1–3 months ahead from 5 different starting months.
- **Models:**

| Model | Idea |
|---|---|
| Naive | next month = this month (baseline) |
| Linear trend | least-squares line on time, per server |
| Holt | exponential smoothing with trend, per server (statsmodels) |
| Ridge | regularised linear regression, pooled over servers |
| Random Forest | 200 shallow trees, pooled |
| LightGBM | gradient boosting, 100 shallow trees, pooled |

Deep learning is not used: about 108 rows is far too few. The reasons and sources are in [01_model_selection_reasons.md](outputs_final/01_model_selection_reasons.md).

## Results (test months Jun – Jul 2026)

| Target | Best model | MAE (pts) | MASE vs Naive |
|---|---|---|---|
| mem_max | Naive | 0.85 | 1.00 |
| mem_avg | Holt / Linear trend (tie) | 0.75 | 0.85 |
| cpu_max | Ridge (set A) | 4.09 | 0.61 |
| cpu_avg | Ridge (set A) | 1.07 | 0.89 |

MAE = average miss in percentage points. MASE < 1 = better than the naive "no change" forecast.

![Test MAE per model, feature set A vs B](outputs_final/comparison/model_comparison.png)

![Full test metrics, feature set A](outputs_final/comparison/metrics_table_test_A.png)

![Walk-forward error by months ahead](outputs_final/comparison/walk_forward_error_by_horizon.png)

## Runway board
Each box shows the value now, the month the straight-line trend crosses the limit, and the growth per month.
- **RED:** 6 months or less to the limit.
- **YELLOW:** 7–12 months.
- **GREEN:** more than 12 months. GREEN is not "never": 15 of 48 server-metric pairs still cross within 24 months.

![Runway board, linear trend](outputs_runway_boards/runway_board_trend.png)

## Repository layout
| Path | What |
|---|---|
| `train_final.py` | Main pipeline: features, 6 models × 2 feature sets, metrics, walk-forward, charts, runway → `outputs_final/` |
| `build_report.py` | Technical mid-review report (Markdown + Word) |
| `build_report_simple.py` | Plain-language report → `outputs_report_simple/` |
| `make_runway_boards.py` | Trend-only / naive-only runway boards → `outputs_runway_boards/` |
| `train.py` | Earlier experiment script (`outputs/`, `outputs_no_rps/`, `outputs_with_rps/`) |
| `outputs_final/models/<model>/` | Per-model training log, metrics, predictions, charts, summary |
| `outputs_final/comparison/` | All-model metrics (xlsx + PowerPoint-ready tables), comparison charts, runway |
| `outputs_final/README.md` | Full list of every output file |

## How to run
```
pip install pandas numpy scikit-learn statsmodels lightgbm matplotlib openpyxl python-docx
python train_final.py
python build_report.py
python make_runway_boards.py
python build_report_simple.py
```
Run from the project folder, with the data CSV in the top folder. The scripts never overwrite an existing output folder. See [HOW_TO_RUN.txt](HOW_TO_RUN.txt).

## Limitations
- Only 8 real months; 4 months of server data are simulated.
- The test covers only 2 months. Results are indicative.
- Recursive forecasts lose accuracy with each month ahead, and the ML models flatten over long horizons.
- The 50% / 60% limits are not yet confirmed. There is no per-server traffic.

## Next steps
- Scale to all ~220 servers.
- Collect 3 years of history, ideally daily.
- Add per-drive disk and per-server traffic.
- Build a traffic forecast model.
- Publish a monthly runway dashboard.

# SAVE MODE: training only (tokens are limited, be brief)

Build the ML part of my LM server-capacity project. **No web search, no report, no long explanations.** Write ONE Python script `train.py`, run it, fix errors, then stop. Only look at the CSV headers and first 5 rows (don't print whole files). Reply at the end in ≤ 10 lines.

## Data (in this folder)
`IMAGINARY-DUMMY_redis_kafka_2025-08_to_2026-07_full_year.csv`: 144 rows = 12 servers (6 Redis, 6 Kafka Broker) × 12 months (Aug 2025 – Jul 2026). One row = one server in one month.
Columns: `month,id,service,group,cpu_min,cpu_avg,cpu_max,mem_min,mem_avg,mem_max,disk_pct_full,source,disk_source,rps,rps_source,tps_max,tps_avg,tps_source,load_scope`. `rps/tps` are whole-app values (same for every server in a month). `source` = real/imaginary. Keep it in outputs.

## 1. Build training data (`outputs/training_data.csv`)
One row per server per target month t, using a 3-month look-back:
- service (one-hot), group
- t-1, t-2, t-3 values of: cpu_avg, cpu_max, mem_avg, mem_max, disk_pct_full, rps, tps_avg, tps_max
- target-month calendar: month sin/cos, is_lebaran (Mar 2026; Mar 2025), is_year_end (Dec), is_harbolnas (Nov–Dec)
- target = value at month t
→ 9 rows per server, 108 rows total. Targets to model: **mem_max, mem_avg, cpu_max, cpu_avg**.

## 2. Split 80/20 by TIME (never random)
Train = target months Nov 2025 – May 2026 (~78%), Test = Jun – Jul 2026 (~22%, real data). Print the exact months.

## 3. Models (same split for all)
1. Naive (next = last month)
2. Linear trend per server (straight line on time through that server's training months, extended)
3. Holt exponential smoothing per server (statsmodels, trend="add")
4. Ridge regression, pooled
5. Random Forest, pooled (n_estimators=200, max_depth=4, random_state=42)
6. XGBoost or LightGBM, pooled (small: max_depth=3, n_estimators=100). If not installed, use sklearn GradientBoostingRegressor.

## 4. Metrics → `outputs/metrics.csv` (+ .xlsx)
For each model × target, on train AND test: **MAE, RMSE, MAPE, R²**. Mark the best model per target by test MAE. Print one compact table: model × target, test MAE only.

## 5. Two charts (`outputs/charts/`)
1. `model_comparison.png`: test MAE per model, one panel per target.
2. `ml_vs_trend_REDIS.png`: busiest Redis server, mem_avg: actual (all 12 months, simulated months Aug–Nov 2025 shaded/labelled) + best ML model forecast + linear-trend forecast, recursively 24 months ahead, with a red dashed **60% memory limit** line. Annotate the month each line crosses 60%. (For future rps/tps inputs, extend each with a simple linear trend.)

## 6. Runway → `outputs/runway.csv`
Best model per target, recursive 24-month forecast per server: month it crosses the limit (CPU 50%, memory 60%), or ">24 months".

## Rules
- requirements: pandas, numpy, scikit-learn, statsmodels, matplotlib, openpyxl (+ xgboost if available).
- Don't use deep learning. Don't invent data.
- If the trend/naive beats ML, that's fine. Just report it.
- End reply: best model per target + test MAE + Redis 60% crossing month. Nothing else.

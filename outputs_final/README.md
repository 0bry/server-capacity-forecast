# outputs_final - file list

Source data: `IMAGINARY-DUMMY_redis_kafka_2025-08_to_2026-07_full_year.csv` (server metrics Aug-Nov 2025 simulated, Dec 2025-Jul 2026 real; RPS real all months; TPS simulated from Jan 2026).
Produced by `train_final.py` (models, charts) and `build_report.py` (report) in the project folder. Earlier folders `outputs/`, `outputs_no_rps/`, `outputs_with_rps/` are unchanged.

## Top level and data
- `01_model_selection_reasons.md`: Why each of the 6 models (and no deep learning), with checked source links
- `02_mid_review_report.md`: Mid-review report for the department head (Markdown)
- `02_mid_review_report.docx`: Same report as Word, charts embedded
- `data/training_data_A.csv`: 108 training rows, feature set A (no RPS/TPS)
- `data/training_data_B.csv`: 108 training rows, feature set B (with RPS/TPS)

## comparison/
- `comparison/metrics_all_models.xlsx`: All metrics (long sheet + A/B x train/test pivots + walk-forward)
- `comparison/metrics_table_test_A.png`: PowerPoint table, test metrics, set A (best per target in green)
- `comparison/metrics_table_test_B.png`: Same, set B
- `comparison/metrics_table_train_A.png`: PowerPoint table, train metrics, set A
- `comparison/metrics_table_train_B.png`: Same, set B
- `comparison/model_comparison.png`: Test MAE per model per target, A vs B
- `comparison/ml_vs_trend_REDIS.png`: Busiest Redis memory avg: actual, 24-month trend, 6-month best ML, 60% line
- `comparison/redis_vs_kafka_memory.png`: Memory avg over time, all 12 servers, by service
- `comparison/runway.csv`: Per server x metric: limit crossing month (trend and best model) and RED/YELLOW/GREEN
- `comparison/runway_board.png`: Runway board image
- `comparison/walk_forward_summary.csv`: Walk-forward MAE by model, feature set, target, horizon (1-3 months)
- `comparison/walk_forward_all_forecasts.csv`: Every walk-forward forecast vs actual
- `comparison/walk_forward_error_by_horizon.png`: Walk-forward MAE vs months ahead, all models
- `comparison/report_facts.json`: Numbers quoted in the report (slopes, correlations, crossings, warnings)

## models/<model>/ (Naive, LinearTrend, Holt, Ridge, RandomForest, LightGBM): same 9 files each
- `training_log.txt`: start/end time, features, hyperparameters, months, row counts, fit details, warnings
- `metrics.csv`: MAE, RMSE, MAPE, R2, MASE vs Naive, % improvement vs Naive; train+test; A and B
- `predictions.csv`: server, month, actual, predicted, error, split, data source
- `predicted_vs_actual_A.png`: predicted vs actual, set A (train o / test ^, 45-degree line)
- `predicted_vs_actual_B.png`: same, set B
- `residuals_A.png`: error per month, set A
- `residuals_B.png`: error per month, set B
- `error_by_horizon.png`: walk-forward MAE at 1/2/3 months ahead, A vs B
- `summary.md`: plain-language summary, best/worst target, over-fitting check

# Holt

- **How it works:** Holt's exponential smoothing: keeps a running level and a running trend for each server, giving more weight to recent months, and extends them.
- **Best target (lowest error vs Naive, set A):** cpu_max: test MAE 5.19 pts, MASE 0.77.
- **Worst target:** cpu_avg: test MAE 1.94 pts, MASE 1.60.
- **Overfitting check (test MAE / train MAE, set A):** cpu_avg 3.33, cpu_max 1.2, mem_avg 2.41, mem_max 1.25. Ratios well above 2 mean the model fits training months much better than unseen months (over-fitting).
- **A vs B (test MAE):** mem_max 1.26 vs 1.26, mem_avg 0.75 vs 0.75, cpu_max 5.19 vs 5.19, cpu_avg 1.94 vs 1.94
- **Best model for:** mem_avg (A), mem_avg (B) (lowest test MAE within a feature set).
- Walk-forward MAE 1/2/3 months ahead for mem_avg (A): 0.52 / 0.62 / 0.86

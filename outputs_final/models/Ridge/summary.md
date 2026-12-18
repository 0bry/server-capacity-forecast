# Ridge

- **How it works:** A linear regression over all servers at once using the last 3 months and calendar flags; a penalty (alpha) shrinks coefficients to avoid over-fitting on few rows.
- **Best target (lowest error vs Naive, set A):** cpu_max: test MAE 4.09 pts, MASE 0.61.
- **Worst target:** mem_max: test MAE 1.02 pts, MASE 1.20.
- **Overfitting check (test MAE / train MAE, set A):** cpu_avg 1.95, cpu_max 0.91, mem_avg 2.08, mem_max 1.07. Ratios well above 2 mean the model fits training months much better than unseen months (over-fitting).
- **A vs B (test MAE):** mem_max 1.02 vs 1.98, mem_avg 0.90 vs 0.93, cpu_max 4.09 vs 5.81, cpu_avg 1.07 vs 1.15
- **Best model for:** cpu_max (A), cpu_avg (A), cpu_avg (B) (lowest test MAE within a feature set).
- Walk-forward MAE 1/2/3 months ahead for mem_avg (A): 0.91 / 1.52 / 2.49

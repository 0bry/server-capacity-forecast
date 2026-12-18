# Naive

- **How it works:** Assumes next month looks exactly like this month. It is the 'do nothing' baseline every other model must beat.
- **Best target (lowest error vs Naive, set A):** cpu_avg: test MAE 1.21 pts, MASE 1.00.
- **Worst target:** cpu_avg: test MAE 1.21 pts, MASE 1.00.
- **Overfitting check (test MAE / train MAE, set A):** cpu_avg 1.56, cpu_max 1.04, mem_avg 0.77, mem_max 0.43. Naive has no fitted parameters, so the gap only reflects that test months differ from train months.
- **A vs B (test MAE):** mem_max 0.85 vs 0.85, mem_avg 0.88 vs 0.88, cpu_max 6.71 vs 6.71, cpu_avg 1.21 vs 1.21
- **Best model for:** mem_max (A), mem_max (B) (lowest test MAE within a feature set).
- Walk-forward MAE 1/2/3 months ahead for mem_avg (A): 1.07 / 1.93 / 2.94

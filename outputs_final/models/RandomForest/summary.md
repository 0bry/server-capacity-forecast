# RandomForest

- **How it works:** Averages 200 shallow decision trees, each trained on a random resample of rows. Robust, but cannot predict values outside the range seen in training.
- **Best target (lowest error vs Naive, set A):** cpu_max: test MAE 4.98 pts, MASE 0.74.
- **Worst target:** mem_max: test MAE 2.09 pts, MASE 2.46.
- **Overfitting check (test MAE / train MAE, set A):** cpu_avg 5.09, cpu_max 1.55, mem_avg 4.98, mem_max 3.19. Ratios well above 2 mean the model fits training months much better than unseen months (over-fitting).
- **A vs B (test MAE):** mem_max 2.09 vs 1.66, mem_avg 1.41 vs 1.42, cpu_max 4.98 vs 5.02, cpu_avg 1.72 vs 1.73
- **Best model for:** cpu_max (B) (lowest test MAE within a feature set).
- Walk-forward MAE 1/2/3 months ahead for mem_avg (A): 1.18 / 1.98 / 2.80

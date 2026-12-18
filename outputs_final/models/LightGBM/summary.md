# LightGBM

- **How it works:** Gradient boosting: builds 100 small trees one after another, each correcting the previous ones' errors. Like the forest, it cannot extrapolate beyond training values.
- **Best target (lowest error vs Naive, set A):** cpu_max: test MAE 5.95 pts, MASE 0.89.
- **Worst target:** mem_max: test MAE 1.62 pts, MASE 1.91.
- **Overfitting check (test MAE / train MAE, set A):** cpu_avg 11.57, cpu_max 3.97, mem_avg 14.72, mem_max 8.59. Ratios well above 2 mean the model fits training months much better than unseen months (over-fitting).
- **A vs B (test MAE):** mem_max 1.62 vs 1.49, mem_avg 1.56 vs 1.56, cpu_max 5.95 vs 5.78, cpu_avg 1.85 vs 1.83
- **Best model for:** no target (lowest test MAE within a feature set).
- Walk-forward MAE 1/2/3 months ahead for mem_avg (A): 1.16 / 1.98 / 2.88

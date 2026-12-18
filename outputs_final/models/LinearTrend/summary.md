# LinearTrend

- **How it works:** Draws a straight line through each server's monthly values (least squares) and extends it. The slope is the growth per month.
- **Best target (lowest error vs Naive, set A):** cpu_max: test MAE 5.19 pts, MASE 0.77.
- **Worst target:** mem_max: test MAE 1.26 pts, MASE 1.48.
- **Overfitting check (test MAE / train MAE, set A):** cpu_avg 2.68, cpu_max 1.2, mem_avg 2.41, mem_max 1.25. Ratios well above 2 mean the model fits training months much better than unseen months (over-fitting).
- **A vs B (test MAE):** mem_max 1.26 vs 1.26, mem_avg 0.75 vs 0.75, cpu_max 5.19 vs 5.19, cpu_avg 1.72 vs 1.72
- **Best model for:** no target (lowest test MAE within a feature set).
- Walk-forward MAE 1/2/3 months ahead for mem_avg (A): 0.53 / 0.59 / 0.67

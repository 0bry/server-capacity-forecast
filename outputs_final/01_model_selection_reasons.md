# Why these 6 models

This project has 12 servers and 12 months of data. That gives about 108 training rows once each row needs a 3-month look-back. With this little data, models must be simple, and at least one baseline must be easy to explain. Every link below was checked on 17 Dec 2026. Bullets marked *(our results)* come from this project's own runs, not from a source.

## 1. Naive ("next month = this month")
- It is the standard benchmark in forecasting textbooks. Any model worth using must beat it. Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (FPP3), §5.2 "Some simple forecasting methods": https://otexts.com/fpp3/simple-methods.html
- The MASE accuracy measure is defined relative to naive forecasts, so MASE < 1 means "better than naive". Hyndman & Koehler (2006), "Another look at measures of forecast accuracy", *Int. J. Forecasting*: https://doi.org/10.1016/j.ijforecast.2006.03.001 and FPP3 §5.8: https://otexts.com/fpp3/accuracy.html
- **Strength:** it has no parameters, so it cannot over-fit and works with any amount of data.
- **Weakness:** it never predicts growth, so on its own it can never warn that a limit is coming.

## 2. Linear trend (least-squares line on time, per server)
- A time trend is the simplest predictor in time-series regression. FPP3 ch. 7 "Time series regression models": https://otexts.com/fpp3/regression.html
- The slope reads directly as "growth in percentage points per month", which makes it easy to explain to non-specialists.
- **Small data:** it fits only 2 parameters per server, so 8–12 points are enough.
- **Weakness:** it assumes the growth stays constant forever and ignores turning points or saturation. Long forecasts are only "if nothing changes" scenarios.

## 3. Holt's linear trend (exponential smoothing, ETS)
- It extends simple exponential smoothing with a trend component, giving more weight to recent months. FPP3 §8.2: https://otexts.com/fpp3/holt.html
- Implementation: `statsmodels.tsa.holtwinters.ExponentialSmoothing(trend="add")`: https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html
- **Strength:** it adapts when the slope changes and has few parameters (level, trend, two smoothing weights).
- **Weakness:** with only 10 training points, the smoothing weights are poorly determined. *(our results)* Statsmodels raised numerical warnings during fitting, and the fitted Holt model behaved almost exactly like the straight-line trend.

## 4. Ridge regression (pooled over all servers)
- This is linear regression with an L2 penalty that shrinks coefficients. It is designed for correlated inputs such as consecutive monthly lags. Hoerl & Kennard (1970), "Ridge Regression: Biased Estimation for Nonorthogonal Problems", *Technometrics*: https://doi.org/10.1080/00401706.1970.10488634 · scikit-learn guide: https://scikit-learn.org/stable/modules/linear_model.html
- **Small data:** pooling all 12 servers turns 12 short series into one table of 84 training rows. The penalty keeps the model stable even with 20–29 inputs.
- **Strength:** it can use calendar flags and RPS/TPS, and its coefficients can be read directly.
- **Weakness:** each step of a recursive forecast feeds its own predictions back in, so errors compound. *(our results)* Over long horizons the growth tends to flatten, so Ridge is shown only 6 months ahead.

## 5. Random Forest (pooled)
- It averages many decision trees, each trained on a bootstrap sample of the rows. Breiman (2001), "Random Forests", *Machine Learning*: https://doi.org/10.1023/A:1010933404324 · scikit-learn guide: https://scikit-learn.org/stable/modules/ensemble.html
- **Strength:** it captures non-linear effects and interactions with little tuning, and averaging the trees reduces variance.
- **Weakness:** a tree predicts averages of training values, so the forest cannot forecast values higher than any seen in training. That is a serious limitation for growing memory.
- **Small data:** shallow trees (max_depth=4) are needed to limit over-fitting. *(our results)* The train/test gap still shows over-fitting.

## 6. LightGBM (gradient boosting, pooled). This is the one that actually ran; XGBoost is not installed.
- It builds trees one after another, each correcting the previous trees' errors. Ke et al. (2017), "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", NeurIPS: https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html
- The LightGBM docs warn that its leaf-wise tree growth can over-fit when data is small, and recommend limiting `max_depth` and using a larger `min_data_in_leaf`. https://lightgbm.readthedocs.io/en/latest/Features.html and https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html
- **Strength:** it is very accurate on large tabular datasets and fast.
- **Weakness:** it has the same no-extrapolation limit as Random Forest. With 84 rows it fits the training months almost perfectly and does worse on unseen months *(our results)*.

## Why we did not use deep learning (LSTM, neural networks)
- In a large comparison on monthly series, simple statistical methods beat machine-learning and neural-network methods (including MLP, RNN and LSTM) at all forecast horizons, while costing far more computation. Makridakis, Spiliotis & Assimakopoulos (2018), *PLOS ONE*: https://doi.org/10.1371/journal.pone.0194889
- In the M4 competition (100,000 series), pure ML methods performed poorly. The best methods were combinations of statistical methods, or hybrids of statistical methods and ML. Makridakis et al. (2020), *Int. J. Forecasting*: https://doi.org/10.1016/j.ijforecast.2019.04.014
- Neural networks have thousands of weights. With ≈108 rows they would memorise the data instead of learning from it. FPP3 ch. 12 covers neural-network autoregression as an advanced method: https://otexts.com/fpp3/nnetar.html
- Deep learning can be reconsidered once there are 3 years of history for all ~220 servers.

## Evaluation method
- The split is by time, not random, and a rolling-origin (walk-forward) check is added. Both follow FPP3 §5.10 "Time series cross-validation": https://otexts.com/fpp3/tscv.html · scikit-learn `TimeSeriesSplit`: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html

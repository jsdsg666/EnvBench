# evaluate_baseline · Model testing

Use the same eight metrics for each submission. The [scorer](../evaluation_scripts/scoring.py) retains raw values and maps each metric to a score from **0 (worst) to 1 (best)**. Each summary averages the applicable normalized scores with equal weights. Include zeros and omit undefined scores.

- `predictive` averages R², PHR and WAPE, including for `predictions_only` submissions. It is `null` if all three are undefined.
- `testing` averages all eight metrics for a complete run. When all eight apply, each contributes **12.5%**. For `predictions_only`, `testing` is `null`.

For [multiple test folds](../evaluation_protocol/protocol.md#paper-splits-and-statistics), score all out-of-sample rows of a task together. Sum inference times across folds and use the maximum MPC of one deployed fold. The separate paper comparison can average fold R² or use a correlation statistic. These choices leave the eight scores unchanged.

Let $C(z)=\min(1,\max(0,z))$. For each test row $i$, let $y_i$ be the observation, $\hat y_i$ the prediction and $e_i=\hat y_i-y_i$ the signed error.

| Key | Metric | Raw value | Normalized score |
| --- | --- | --- | --- |
| R2 | Coefficient of determination | $1-\sum_i e_i^2/\sum_i(y_i-\bar y)^2$ | $C(R^2)$ |
| PHR | Prediction hit rate | Percentage of nonzero observations with a prediction within ±10% | $\mathrm{PHR}/100$ |
| WAPE | Weighted absolute percentage error | $100\sum_i\lvert e_i\rvert/\sum_i\lvert y_i\rvert$ | $C(1-\mathrm{WAPE}/50)$ |
| PBIAS | Percent bias | $100\sum_i e_i/\sum_i y_i$ | $C(1-\lvert\mathrm{PBIAS}\rvert/20)$ |
| PCC | Pearson correlation coefficient | $r=\mathrm{corr}(y,\hat y)$ | $C(r)$ |
| ITPS | Inference time per sample | $1000\,\mathrm{IT}/n$ in ms/sample | $B(\mathrm{ITPS},0.0001,0.1)$ |
| MPC | Model parameter count | Number of fitted scalar parameters | $B(\mathrm{MPC},5,100000)$ |
| VRA | Variable reading accuracy | $50(H/(N+E)+D)$ in percent | $\mathrm{VRA}/100$ |

## Prediction metrics

Calculate each metric once over the pooled test rows. Keep negative raw R² and PCC values. For a positive total observed concentration, positive PBIAS indicates overprediction and negative PBIAS indicates underprediction. WAPE counts errors in both directions without cancellation.

PHR includes both endpoints of $[y_i-0.1\lvert y_i\rvert,y_i+0.1\lvert y_i\rvert]$. For example, an observation of 10 admits predictions from 9 through 11. Exclude only exact observed zeros from PHR. Keep those rows in the other metrics.

- Constant observations make R² and PCC undefined. All-zero observations also make PHR and WAPE undefined. PBIAS is undefined whenever the sum of observations is zero.
- For these observation-dependent cases, report `null` for both the raw value and the score and omit the metric from the mean.
- If the observations vary but the predictions are constant, raw PCC is `null` and its score is **0**. Include that zero in the mean.

## Inference cost and model size

Use the total measured prediction time `IT` in seconds and the full test row count $n$. Apply the following decreasing logarithmic scale to ITPS and MPC, using the bounds in the table.

$$
B(x,L,U)=
\begin{cases}
1 & x\le L,\\
\log_{10}(U/x)/\log_{10}(U/L) & L<x<U,\\
0 & x\ge U.
\end{cases}
$$

Count coefficients and intercepts for linear regression, weights and biases for neural networks, and split thresholds and leaf values for trees. Count shared parameters once and include the XGBoost base score once. Exclude feature indices, imputation and scaling statistics, search settings and optimizer state.

For boosted trees include fitted initial constants, and for AdaBoost include the fitted estimator weights. Count one threshold per level of each symmetric CatBoost tree plus its leaves and the model bias. Stacking counts the final base learners and combining regressor. A Gaussian process counts fitted kernel parameters and dual coefficients. A kernel SVR counts support vector coordinates, dual coefficients and intercept. LinearSVR counts coefficients and intercept. A persistence predictor has zero fitted parameters.

## Variable reading accuracy

Compare the recorded source names `input_columns` and `target_column` with `feature[].name` and `label.name` in the task JSON. Matches are case-sensitive. Predictor order is irrelevant.

- $N$ is the number of required predictors. $H$ counts distinct required predictors read. $E$ counts extra or duplicate entries, including any response used as a predictor.
- $D$ is 1 for an exact response match and 0 otherwise. A missing predictor list or response name earns zero for its half of VRA.

A complete run requires both cost measurements. A declared `testing_failed` run receives zero for every normalized score, `predictive` and `testing`. See the [evaluation protocol](../evaluation_protocol/protocol.md) for files and commands.

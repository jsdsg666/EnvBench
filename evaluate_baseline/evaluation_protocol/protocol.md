# Baseline evaluation protocol

The [36 tasks](../../task/task_description/) include 6 plant-level and 30 unit-level tasks from 32 papers. Each task specifies one response, its predictors, source data and evaluation split. Report plant and unit results separately.

## Run the baselines

From the repository root (`githubcode/`), use Python 3.12 with the [pinned dependencies](requirements.txt).

```sh
python -m pip install -r evaluate_baseline/evaluation_protocol/requirements.txt
python evaluate_baseline/evaluation_scripts/baseline.py --task task1
```

The [runner](../evaluation_scripts/baseline.py) writes `metrics.csv`, `predictions.csv` and one directory per model under `result_baseline/task1/`. Omit `--task task1` to run all tasks. Use a fresh `--output` directory for another run.

- **ORI** implements the [selected reference model](../evaluation_scripts/ori_models/) from each paper. This may be a comparator, such as persistence in task 10.
- **LIN** uses median imputation, standardization and ordinary least squares with an intercept.
- **DNN** uses the same preprocessing, a standardized target and two ReLU layers of 64 and 32 units. Adam runs for up to 500 epochs with seed 42.

## Benchmark data

Use the supplied CSV files. Benchmark splits may differ from the original studies. In the [task metadata](task_evidence.json), the `shared_rows` counts identify test rows matching non-test inputs and the subset also matching their targets, excluding row IDs.

## Paper splits and statistics

For ordinary holdouts, fit on `nontest.csv` and predict from the declared inputs of `test.csv`. Return `row_id,prediction` in test order. Use IDs only for alignment. Exclude current labels and future observations. For tasks 10 and 30, the runner calls each fitted model on one row at a time in strictly increasing timestamp order. It sums the inference times across rows. Tasks using concurrent effluent measurements support retrospective estimation only.

- **Task 1** starts with 6,294 rows through 2005. Refit on all earlier years before testing each of 2006, 2007 and 2008. Use `ln(Coliform_inf)` and return 1,917 rows of `DateSerial,Stage,prediction` for `BOD5_eff`. Compare the mean annual R² with 0.449.
- **Task 36** stores the first split. Sort all 90 rows by numeric ID and run `ShuffleSplit(n_splits=30, test_size=0.2, random_state=42)`. Refit on 72 rows for each 18-row test set. Prefix IDs with the two-digit repeat number, e.g. `01:41`. Compare the mean of 30 R² values.
- **Task 14** uses standard R² recalculated from the four test observations and ANN predictions in Table 1 (0.98847). The published value of 0.9971 matches Pearson r.
- **Task 32** retains the published value of 0.919 for N₂O flux. Use squared Pearson correlation for comparison with the published statistic.

The [eight benchmark metrics](../evaluation_metrics/metric.md) always use all held-out predictions within each task, with R² defined as 1 − SSE/SST. Across folds, sum prediction times and use the largest fitted model's parameter count. Timing varies with hardware and runtime.

# WWTP-SimBench

WWTP-SimBench evaluates large language models on 36 wastewater treatment prediction tasks drawn from 32 studies. The repository includes task definitions, fixed data splits and three baseline models. Each run generates predictions and scores for the submitted Python programs.

<details>
<summary>中文简介</summary>

WWTP-SimBench 汇集了 32 篇论文中的 36 个污水处理预测任务，用于评估大语言模型在污水处理过程模拟中的表现。 仓库提供任务说明、固定的数据集划分和三种基线模型。每次运行都会为提交的 Python 程序生成预测结果和评分。

</details>

## Run the baselines

Run the commands from the repository root. The examples use PowerShell and Python 3.12. The [worker requirements](evaluate_baseline/evaluation_protocol/requirements.txt) are sufficient for baseline runs and offline scoring.

```powershell
py -3.12 -m venv .venv-worker
$worker = (Resolve-Path .venv-worker/Scripts/python.exe).Path
& $worker -m pip install -r evaluate_baseline/evaluation_protocol/requirements.txt
& $worker evaluate_baseline/evaluation_scripts/baseline.py --task task1
```

Open `result_baseline/task1/metrics.csv` for ORI (the paper's selected reference method), LIN (linear regression) and DNN (neural network). For all 36 tasks, omit `--task task1` on a fresh run. The runner protects existing outputs. Use a new `--output` directory for a separate experiment.

To rescore one saved submission, run

```powershell
$trial = 'result_baseline/task1/ori'
& $worker evaluate_baseline --task task1 --predictions "$trial/predictions.csv" --measurements "$trial/measurements.json"
```

## Run language models

The controller uses a separate environment because it has different dependencies. Execution of submitted code requires Windows AppContainer. Keep credentials outside the repository. Configure the providers you plan to use as described in the [LLM protocol](evaluate_llm/evaluation_protocol/protocol.md).

```powershell
py -3.12 -m venv .venv-sdk
$sdk = (Resolve-Path .venv-sdk/Scripts/python.exe).Path
& $sdk -m pip install -r evaluate_llm/evaluation_protocol/requirements-sdk.txt
$runner = 'evaluate_llm/evaluation_scripts/run_sdk.py'
$options = @('--worker-python', $worker, '--tasks', 'task1', '--models', '6.3astra_1', 'claude-haiku-5-5_1', 'gemini-4-hydrogen_1')
& $sdk $runner @options --prepare
& $sdk $runner @options --dry-run
```

Preparation and checks make no model requests. The next command starts live trials and can incur charges. Remove unwanted run names from `$options` first.

```powershell
& $sdk $runner @options
```

The runner automatically summarizes finished trials. To rebuild the tables offline, run

```powershell
& $worker evaluate_llm/evaluation_scripts/summarize_sdk.py
```

- `result_llm/<model_id>/taskN/run_1/` contains the prompt, submitted programs, events, usage, scores and any predictions.
- `result_llm/metrics.csv` contains one row per finished trial, including failures. `comparison.csv` compares models by task and includes matching baselines when available in `result_baseline/`.
- `predictions.csv`, `run_summary.csv`, `task_summary.csv` and `model_summary.csv` contain the aligned predictions and summaries.

The [eight simulation metrics](evaluate_baseline/evaluation_metrics/metric.md) apply to all methods. The [four process metrics](evaluate_llm/evaluation_metrics/metric.md) apply to LLM trials.

## Data and interpretation

Each [task definition](task/task_description/) identifies the study, dataset URL, predictors, response and limitations. See the [baseline protocol](evaluate_baseline/evaluation_protocol/protocol.md) for fold rules and paper comparisons, and the [task metadata](evaluate_baseline/evaluation_protocol/task_evidence.json) for references and repeated observations. Refer to the original sources for credit and dataset reuse terms.

Test outcomes are included for local scoring. Treat runs on these public data as reproducible benchmark evaluations. Independent blind validation requires fresh held-out data.

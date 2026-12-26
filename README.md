<p align="center">
  <img src="logo.svg" width="144" alt="WWSimBench logo">
</p>

<h1 align="center">WWSimBench</h1>

<p align="center">
  A benchmark for LLMs on <strong>36 wastewater treatment prediction tasks</strong> from <strong>32 studies</strong>.<br>
  基于 <strong>32 篇论文</strong>中的 <strong>36 个污水处理预测任务</strong>，评估大语言模型的过程模拟能力。
</p>

https://github.com/user-attachments/assets/17de897b-dc8e-4041-b796-fec25864b180

<details name="language">
<summary><strong>简体中文</strong></summary>

[演示视频（MP4，35 秒）](sivideo_edited.mp4) · 输入一条提示后，Codex 用三个随机种子分别在全部 36 个任务上运行线性回归（LIN）基线，再对 108 次运行的预测结果逐一重新评分。

仓库提供任务说明、固定的数据集划分和三种基线模型。每次运行都会为提交的 Python 程序生成预测结果和评分。

## 运行基线模型

请在仓库根目录下执行以下命令。示例使用 PowerShell 和 Python 3.12。安装[执行环境依赖](evaluate_baseline/evaluation_protocol/requirements.txt)后，即可运行基线模型并进行离线评分。

```powershell
py -3.12 -m venv .venv-worker
$worker = (Resolve-Path .venv-worker/Scripts/python.exe).Path
& $worker -m pip install -r evaluate_baseline/evaluation_protocol/requirements.txt
& $worker evaluate_baseline/evaluation_scripts/baseline.py --task task1
```

打开 `result_baseline/task1/metrics.csv`，可查看 ORI（从原论文中选取的参考方法）、LIN（线性回归）和 DNN（神经网络）的评测结果。如需运行全部 36 个任务，请在新一轮运行时省略 `--task task1`。运行程序会保护已有结果。开展独立实验时，请用 `--output` 指定新的输出目录。

如需对已保存的单次提交重新评分，请运行以下命令。

```powershell
$trial = 'result_baseline/task1/ori'
& $worker evaluate_baseline --task task1 --predictions "$trial/predictions.csv" --measurements "$trial/measurements.json"
```

## 运行大语言模型评测

控制程序所需的依赖不同，因此需要单独的运行环境。执行模型提交的代码需要 Windows AppContainer。请将访问凭据保存在仓库之外，并按照[大语言模型评测协议](evaluate_llm/evaluation_protocol/protocol.md)配置要使用的模型服务。

```powershell
py -3.12 -m venv .venv-sdk
$sdk = (Resolve-Path .venv-sdk/Scripts/python.exe).Path
& $sdk -m pip install -r evaluate_llm/evaluation_protocol/requirements-sdk.txt
$runner = 'evaluate_llm/evaluation_scripts/run_sdk.py'
$options = @('--worker-python', $worker, '--tasks', 'task1', '--models', '6.3astra_1', 'claude-haiku-5-5_1', 'gemini-4-hydrogen_1')
& $sdk $runner @options --prepare
& $sdk $runner @options --dry-run
```

准备和检查阶段不会向模型发送请求。下一条命令会正式调用模型，可能产生费用。请先从 `$options` 中移除不需要的运行名称。

```powershell
& $sdk $runner @options
```

程序会自动汇总已结束的试验。如需离线重新生成汇总表，请运行以下命令。

```powershell
& $worker evaluate_llm/evaluation_scripts/summarize_sdk.py
```

- `result_llm/<model_id>/taskN/run_1/` 保存提示词、提交的程序、事件记录、资源用量、评分及生成的预测结果。
- `result_llm/metrics.csv` 为每次已结束的试验保留一行记录，包括失败的试验。`comparison.csv` 按任务比较各模型。如果 `result_baseline/` 中有对应的基线结果，也会一并列出。
- `predictions.csv`、`run_summary.csv`、`task_summary.csv` 和 `model_summary.csv` 分别保存对齐后的预测结果以及按运行、任务和模型汇总的结果。

[八项模拟指标](evaluate_baseline/evaluation_metrics/metric.md)适用于所有方法。[四项过程指标](evaluate_llm/evaluation_metrics/metric.md)适用于大语言模型试验。

## 数据与结果解读

每份[任务说明](task/task_description/)都列出了对应的研究、数据集网址、预测变量、目标变量和任务局限。各折数据的划分规则及与原论文结果的比较方法见[基线评测协议](evaluate_baseline/evaluation_protocol/protocol.md)。参考文献和重复观测记录见[任务元数据](evaluate_baseline/evaluation_protocol/task_evidence.json)。请查阅原始来源，了解署名要求和数据集复用条款。

仓库包含测试集的真实标签，供本地评分使用。基于这些公开数据的实验可用于可复现的基准评测。独立盲测需要另行留出一批此前未使用的数据。

## 许可证

WWSimBench 的代码采用 [MIT 许可证](LICENSE)。第三方数据集沿用各自的使用条款。

</details>

<details name="language" open>
<summary><strong>English</strong></summary>

[Video demo (MP4, 35 s)](sivideo_edited.mp4) · With a single prompt, Codex runs the linear regression (LIN) baseline on all 36 tasks using three random seeds, then rescores the saved predictions for all 108 runs.

The repository includes task definitions, fixed data splits and three baseline models. Each run generates predictions and scores for the submitted Python programs.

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

## License

WWSimBench code is available under the [MIT License](LICENSE). Third-party datasets retain their original terms of use.

</details>

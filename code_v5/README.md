# 无人机分割联邦学习 V5

先运行 `solve.py` 求解切点和资源，再用 `train.py` 读取指定的决策目录进行训练。同一份完整的求解记录可以多次使用。默认实验为 4 架无人机、100 轮、每轮上限 33 秒、每 2 轮聚合一次，随机种子为 43。

## 四个主实验场景

四个场景仅调整单轮时限和逐机训练预算。无人机计算与发射功率、有效算力、服务器、带宽、轨迹、样本和切点决策规则均沿用默认值。

| 场景 | 单轮时限 | UAV1 至 UAV4 的训练预算（J） | 对比重点 |
| --- | ---: | --- | --- |
| S1（默认） | 33 s | 1,300、1,450、1,400、1,350 | 双重约束下的任务完成能力 |
| [S2](configs/relaxed.json) | 70 s | 13,000、14,500、14,000、13,500 | 宽松条件下的系统能耗与模型精度 |
| [新 S3](configs/s3_33s_10x.json) | 33 s | 13,000、14,500、14,000、13,500 | 对比 S1 看预算影响，对比 S2 看时限影响 |
| [新 S4](configs/s3.json) | 70 s | 1,300、1,450、1,400、1,350 | 复用旧 S3 数据，对比 S1 看时限影响，对比 S2 看预算影响 |

四组共用算法源码哈希。区分历史结果时，核对每个目录 `config.json` 中的 `task.epoch_deadline_s` 和 `uav.energy_cap_j`。旧 `s4.json`、`s5.json`、`s6.json` 仅用于 UAV2 的预算敏感性实验。

### 单独补跑新 S3（33 s，10 倍预算）

在仓库根目录使用 GPU 训练环境执行下面的命令。必须保留 `--s3-33s`，省略它会运行旧批次。添加 `--plan` 可只预览任务与参数。

```powershell
python -X utf8 -B .\code_v5\scripts\run_s3_s6.py --s3-33s
```

脚本检查 33 s 时限、四机预算、100 轮计划、CUDA、CLARABEL、数据和权重。先用种子 43 求解 Dynamic 和全部 12 个基线，再在 `cuda:0` 上逐项训练本批求满 100 轮的方案。脚本直接读取每项求解返回的目录，无需手工指定路径。

求解与训练分别输出到含 `S3_33s_10x` 的独立目录。进度和状态见 `code_v5/output/batch_时间_S3_33s_10x_seed43.json`。若部分策略未求满 100 轮，批次标为 `incomplete`，对应策略标为 `solve_incomplete` 并记录原因。请核对结束时的运行异常数。出现异常或没有任何训练完成时，脚本返回非零退出码。

### 单独运行 S2

在仓库根目录、已激活的训练环境中，选择下方任一条命令运行宽松场景。第一条只求解 Dynamic，第二条从头批量求解并训练 13 组。

```powershell
python -X utf8 -B .\code_v5\solve.py --config .\code_v5\configs\relaxed.json --strategy dynamic --title RelaxedDynamic
python -X utf8 -B .\code_v5\experiment.py --batch --config .\code_v5\configs\relaxed.json --seed 43 --device cuda:0 --all-fixed-cuts
```

70 秒场景的 7,000 秒是 100 轮模型时延的上限，不能据此推断一块电池可以支撑同等时长的飞行。

## 复现旧批次（历史编号 S3 至 S6）

下表沿用历史编号。旧 S3 对应四场景设计的新 S4，旧 S4 至 S6 与 S1 仅 UAV2 的训练预算不同。

| 场景 | 单轮时限 | UAV1 至 UAV4 的训练预算（J） | 求解任务 |
| --- | ---: | --- | --- |
| [S3](configs/s3.json) | 70 s | 1,300、1,450、1,400、1,350 | Dynamic 和 12 个基线 |
| [S4](configs/s4.json) | 33 s | 1,300、1,350、1,400、1,350 | Dynamic |
| [S5](configs/s5.json) | 33 s | 1,300、1,400、1,400、1,350 | Dynamic |
| [S6](configs/s6.json) | 33 s | 1,300、1,500、1,400、1,350 | Dynamic |

在仓库根目录使用 GPU 训练环境执行。添加 `--plan` 可仅预览任务和预算。

```powershell
python -X utf8 -B .\code_v5\scripts\run_s3_s6.py
```

脚本先检查 CUDA、CLARABEL、数据和权重，按表格顺序求解全部 16 项，再按相同顺序在 `cuda:0` 上逐项训练。只有本批完成 100 轮求解的任务会进入训练。脚本使用求解返回的具体目录，每次启动都生成独立的 `code_v5/output/batch_时间_S3_S6_seed43.json`，记录每项的状态、求解路径和训练路径。

求解未完成的策略保留已求解轮次和原因，标为 `solve_incomplete`。若其余训练都成功，清单状态为 `incomplete`，脚本正常退出。若发生运行异常，脚本记录错误并继续执行其他任务，最后返回非零退出码。无任何训练完成时也返回非零退出码。

## 在 RTX 3080 主机上批量运行默认场景 S1

在之前运行 V2 至 V4 的 PowerShell 环境中执行。以下路径沿用上一批 seed 43 实验。命令会先检查数据、预训练权重、CLARABEL 和 CUDA，再逐组求解，全部求解结束后串行训练。训练自动使用该组本次求解返回的 `output_dir`。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $PSNativeCommandUseErrorActionPreference = $false
    Set-Location -LiteralPath 'D:\Wangshiyu\Work1SFL\code'
    git switch main
    if ($LASTEXITCODE -ne 0) { throw '切换 main 失败，已停止。' }
    git pull --ff-only origin main
    if ($LASTEXITCODE -ne 0) { throw 'Git 更新失败，已停止。' }
    $py = if (Test-Path '..\.venv-gpu\Scripts\python.exe') { '..\.venv-gpu\Scripts\python.exe' } else { 'python' }
    & $py -X utf8 -B .\code_v5\experiment.py --batch --seed 43 --device cuda:0 --all-fixed-cuts
    if ($LASTEXITCODE -ne 0) { Write-Warning '批次未全部完成，请核对上方错误和批次清单。' }
}
```

| 顺序 | 运行内容 | 组数 |
| --- | --- | ---: |
| 1 | Dynamic | 1 |
| 2 | 固定切点、优化资源，P0、P2、P4、P6、P8 | 5 |
| 3 | 动态切点、固定资源 | 1 |
| 4 | 固定切点、固定资源，P0、P2、P4、P6、P8 | 5 |
| 5 | 随机切点与资源 | 1 |

上面的命令共 13 组，每组默认 100 轮。删去 `--all-fixed-cuts` 时，双固定策略只运行 P0，合计 9 组，和 V4 的 seed 43 对照范围一致。若要统一覆盖实验参数，可传 `--config` 指定 V5 JSON。

每次启动都会创建新批次。进度和结果实时写入 `code_v5/output/batch_时间_seed43.json`，其中的 `solve_dir` 和 `train_dir` 是各组的实际路径。求解失败的组跳过训练，其他组继续。任一组失败时最终返回非零退出码。训练时只使用一张 GPU，求解使用 CPU。

**默认时延和能量约束**适用于全部 13 组。每轮上限 33 秒，100 轮的模型时延上限为 3,300 秒（55 分钟），不含求解器和 GPU 的实际运行时间。无人机 1 至 4 的训练预算分别为 1,300、1,450、1,400、1,350 J，仅扣除机载动态计算和上行发射能耗。飞行、标注和设备静态功耗另行预留。

**未完成组的处理**。即使把每轮 33 秒全部用于本地计算，4 号机全程固定 P6 或 P8 所需的计算能量也超过预算。批次会保留未完成组的求解记录，跳过该组训练，继续处理其他组。批次状态为 `incomplete` 时，请结合清单和各组的 `summary.json` 核对原因，单独报告未完成组的轮数。退出码 2 也可能表示环境检查失败，如果没有生成本次清单，请查看启动时的报错。可在仓库根目录另开 PowerShell 查看最近一次批次。

```powershell
$batch = Get-ChildItem .\code_v5\output\batch_*.json | Sort-Object Name -Descending | Select-Object -First 1
(Get-Content -LiteralPath $batch.FullName -Raw -Encoding UTF8 | ConvertFrom-Json).jobs |
    Format-Table title, status, processed_samples, training_duration_s, training_wall_s -AutoSize
```

## 单独求解与训练

把 `code_v5` 放到原工程的 `code` 下，与 `code_v2` 并列。在已运行过 V2 至 V4 的 Python 环境中，打开 `code_v5` 目录的 PowerShell。V5 不导入旧版 Python 模块，默认复用下列文件。

```text
Work1SFL/
├── DataSet/CBCL StreetScenes/
│   ├── Images.zip
│   └── Annotations.zip
└── code/
    ├── code_v2/resnet18-f37072fd.pth
    └── code_v5/
```

先确认当前解释器能看到 GPU 和 CLARABEL。在旧版环境中能通过此检查即可沿用。

```powershell
python -B -c "import sys, numpy, PIL, torch, cvxpy, clarabel; print(sys.executable); print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); assert 'CLARABEL' in cvxpy.installed_solvers()"
```

下方命令可直接在同一 PowerShell 会话中分两次执行。求解结束时的 JSON 包含唯一的 `output_dir`，无需手动挑选最新文件夹。省略 `--quiet` 可显示逐轮求解进度。两个入口的进度写入标准错误流，标准输出保留给结果 JSON。

### 第一步　独立求解

```powershell
$plan = python -B solve.py --strategy dynamic --title Dynamic --quiet | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $plan.status -ne 'completed') { throw '求解未完成，请检查求解目录中的 run.json 和 summary.json' }
$plan.output_dir
```

默认使用 CPU 并行评估 625 种切点组合。每个预测轮次使用已知的样本量，信道用已有历史窗口预测，实际执行前按当轮信道重新检查。较慢的主机可用 `--split-workers 2`，内存有限时可设为 1。求解不加载预训练权重，只记录权重文件摘要。

### 第二步　读取决策，在 GPU 训练

```powershell
python -B train.py --solve-dir "$($plan.output_dir)" --device cuda:0
```

在新会话中，直接用实际的完整求解目录替代 `"$($plan.output_dir)"`。省略 `--device` 时默认自动选择 CUDA，无可用 CUDA 时使用 CPU。显式给出 `cuda:0` 时若不可用会报错，适合在 3080 主机上确认训练设备。训练目录的 `run.json` 记录设备及 CUDA 版本。

**跨电脑运行**时，复制整个求解目录。若数据或权重换了位置，可以显式传入下方两个路径。示例盘符和目录名按主机实际情况替换。

```powershell
python -B train.py --solve-dir "D:\Work1SFL\code\code_v5\output\求解目录名" --device cuda:0 --data-root "D:\Work1SFL\DataSet\CBCL StreetScenes" --checkpoint "D:\Work1SFL\code\code_v2\resnet18-f37072fd.pth"
```

归档路径已失效时，程序会尝试当前工程中的默认位置。两个 ZIP 的 SHA-256 必须一致。若求解时有权重文件，训练时也会核对其摘要。修改数据、训练轮数、种子、轨迹或模型参数后请重新求解。只需切换实际训练设备时可以复用原求解。

## 四类对照实验

四条命令分别生成独立的求解目录。每个目录都用相同的 `train.py --solve-dir` 入口训练。指定固定切点时用 0、2、4、6、8 表示无人机保留的残差块数，P0 仍保留网络开头的卷积等运算。

```powershell
python -B solve.py --strategy fixed_split --split 4 --title FixedSplitP4
python -B solve.py --strategy fixed_resources --title FixedResources
python -B solve.py --strategy random_split_resources --title Random
python -B solve.py --strategy fixed_split_resources --split 4 --title FixedAllP4
```

| 策略 | 切点 | 资源 |
| --- | --- | --- |
| `dynamic` | 按预测窗口总能耗选择 | 逐轮优化频率、上行功率和上下行带宽 |
| `fixed_split` | 全程固定 | 逐轮优化 |
| `fixed_resources` | 以参考资源预测各切点组合的能耗 | 固定参考频率和功率，带宽均分 |
| `random_split_resources` | 周期边界随机提议 | 逐轮随机提议，采用首个通过核验的方案，最多尝试 2048 次 |
| `fixed_split_resources` | 全程固定 | 固定参考资源 |

固定资源方案可能连续选择同一切点。若它与固定切点、固定资源方案的切点和资源完全相同，成本也应一致。判断策略差异时请同时查看 `history.csv` 的切点序列。Dynamic 默认使用 `optimized_window`。显式指定 `--split-objective reference_score` 会改变候选排序规则，应单独标记实验。

## 默认参数和公平比较

日常修改 `config.py` 的 `default_config()` 即可。也可用 `--config` 提供只含待修改字段的 V5 JSON 文件，命令行选项优先。所有相对路径默认由项目位置推导，JSON 内给出的相对路径以 JSON 所在目录为基准。查看参数可运行 `python -B solve.py --help` 和 `python -B train.py --help`。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `seed` | 43 | 数据划分、模型初始化、批次顺序。策略随机流独立 |
| `training.epochs` | 100 | 正偶数，末轮聚合后不下发 |
| `training.batch_size` | 32 | 尾批按实际样本数计权 |
| `data.initial_samples_per_uav` | 500 | 每机首轮进入训练的样本量 |
| `data.initial_buffer` | 20 | 首轮另外预存的已标注样本 |
| `data.min_ready_per_epoch` | 15 | 每轮至少新增的可监督训练样本数 |
| `data.samples_per_epoch` | 10 | 下一轮训练集固定增量，必须严格小于最少就绪量 |
| `task.epoch_deadline_s` | 33 s | 单轮仿真时延上限，完成即进入下一轮 |
| `uav.energy_cap_j` | 1,300、1,450、1,400、1,350 J | 依次为 UAV 1 至 4 的全程训练与上行能量上限 |
| `uav.effective_gflops` | 96、65、52、24 | 依次为 UAV 1 至 4 的有效吞吐量，单位 GFLOP/s |
| `uav.compute_power_max_w` | 5、10、8、3 W | 机载计算功率上限，实际功率按分配的频率计算 |
| `uav.power_max_w` | 0.45、0.48、0.52、0.55 W | 上行发射功率上限 |
| `server.effective_tflops` | 10.4 | 服务器总有效吞吐量，四机均分，单位 TFLOP/s |
| 直线速度、转弯速度 | 2、1 m/s | 给定闭合蛇形轨迹 |
| 上下行带宽 | 各 20 MHz | 分别在四机间分配 |

第 k 轮每机使用同一划分序列的前 `500 + 10 × (k − 1)` 个样本。第 100 轮每机 1,490 个，四机共 5,960 个不同样本。100 轮共处理 398,000 次。各策略按自身时延推进飞行，位置和信道可以不同。比较时固定同一随机种子，核对 `data_fingerprint`、轮数和样本处理次数。

**标注和缓存。** 样本就绪代表已完成采集、上传和服务器标注，相关资源预留。使用 CBCL 已有标注模拟服务器标签表，按样本编号取标签并计算损失，每个激活附带 64 位编号。第 k 轮保证就绪数量下界为 `520 + 15 × (k − 1)`，与训练集的差额是待用缓存。这里采用按轮供给假设，未实测标注吞吐量。调整设备或采集参数后需重新核对最短轮时能否支持设定的就绪量。

**算力与功耗。** 求解沿用 V2 的 64×64 输入、9 类 ResNet-18 五切点算子计数。可用 `train.profile_splits` 对照检查。满频归一化为 1 GHz，模型自动由有效吞吐量计算每 FLOP 周期数，并由最大计算功率计算立方功率系数。RTX 3080 负责执行真实程序，不改变仿真中的硬件参数。

## 结果归档与时间口径

在 `output/` 下为每次求解和每次训练分别新建同级目录，名称含北京时间、标题、源码哈希前 12 位、运行阶段、策略标识和种子。`--output-root` 可以为两阶段分别指定父目录。训练只读取求解记录，不覆盖原数据。

| 文件 | 内容 |
| --- | --- |
| `run.json`、`runtime.json` | 状态、运行环境、源码版本、训练对应的求解目录与决策哈希 |
| `config.json`、`source_snapshot.zip` | 生效参数与六个 Python 源文件的快照 |
| `data_manifest.json`、`split_profiles.json`、`initialization.json` | 场景划分、样本编号、切点负载和权重来源 |
| `decisions.jsonl` | 每轮一条记录，含样本索引、切点、候选、资源、原约束审计、时延与能耗。训练后另有训练和验证指标 |
| `history.csv`、`summary.json` | 逐轮指标和任务汇总，沿用旧版主要字段 |
| `best_validation_model.pt`、`last_aggregated_model.pt` | 训练后保存的最佳验证模型及最后聚合模型，传 `--no-save-checkpoint` 可跳过 |

- **论文主指标**为 `summary.json` 的 `training_duration_s`，等于逐轮 `duration_s` 之和。模型计入分割计算、激活上传、梯度下载、同步上传、服务器聚合及必要的模型下发。求解和训练两份汇总中的模型时延对应同一任务，只取一次。
- **实测时间**中，`decision_wall_s` 包含切点搜索和资源求解，`solver_wall_s` 是其中各轮最终资源求解用时的累计。训练汇总继承原求解计时。训练、验证、测试和保存权重分别看 `training_wall_s`、`validation_wall_s`、`test_wall_s`、`checkpoint_wall_s`。
- **能源**中，`uav_energy_j` 只扣本机计算、激活与编号上传、前缀上传。服务器计算、下行和聚合计入 `server_energy_j`。飞行、标注和待机另行预留。默认值是仿真额度。
- **结果有效性**以 `completed`、`epochs_completed` 和逐轮审计为准。求解失败时查看 `failure`，进程返回非零状态。只有完整的求解目录可训练。若求解候选数值检查未通过，可保留原可行解，实际状态见 `solver_status`。默认相对可行性容差为 2×10⁻⁶。100 轮是经验设定，准确率和收敛性需以正式训练结果判断。

## 代码阅读顺序

1. `config.py` 定义默认值、物理系数和训练计划。
2. `solve.py` 的 `solve_plan` 负责时间推进、策略选择与逐轮扣电。
3. `optimization.py` 的 `evaluate_resources`、`audit_resources`、`solve_resources`、`select_splits` 对应成本、约束、连续资源优化与切点搜索。
4. `baseline/strategies.py` 只实现四种对照策略，共用物理模型。
5. `experiment.py` 负责数据清单、归档及重放校验。
6. `train.py` 负责服务器取标签、分割反向传播、聚合和评估。

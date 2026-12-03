# CFD-AutoLab 第二阶段：多 Reynolds 数 DNN

本阶段新增三输入 `(x/L, y/L, log10(Re))`、三输出 `(u/U, v/U, p'/U²)` 的四层128节点ReLU网络。原单工况模型和已有CFD算例均只读使用。

本阶段已完成实际训练与Benchmark，完成证据由 `results/multi_re/stage2_20261121/comparison/` 的实际验证报告和阶段研究报告确认，每个模型、输入数据和评估结果均保留了可核验的摘要及记录。

## 数据与独立性

| 用途 | Reynolds 数 |
|---|---|
| 完整训练 | 100、200、400、600、800、1000 |
| 验证与最佳轮次选择 | 300 |
| 完整插值Benchmark | 500、700 |
| 完整外推Benchmark | 1200 |

小规模流程先用100、200、400训练，300验证，500测试。500高于小规模训练上限400，故小规模报告将它明确标为外推；完整训练覆盖至1000后，500属于插值。

原有Re100/400/1000分别复用200/200/300网格。新Re200/300/500采用100网格预计算、200网格独立继续松弛；新Re600/800/700/1200采用100和300网格。每个细网格只从同Re的已稳态粗网格取得初猜，再独立通过原有稳态判据。Benchmark各自使用OpenFOAM计算，没有用网络生成真值。

所有工况在相同100×100单元中心坐标双线性插值，不外推，每Re恰好10000点。验证按整个Re划分，不随机拆同一工况的空间点。另提供每个Benchmark原生网格全部单元上的评估指标，保留原始CFD文件。

运动学压力先减去该CFD原生网格的空间均值，再对共同采样网格去均值，两个偏移量均记录。预测压力也独立去自己的均值；CFD均值不传入网络。该处理是压力基准对齐，不调整速度。

输入输出均值、标准差只由该实验选定的训练Re拟合。Re300只用于验证损失和最佳轮次选择。Benchmark参考不参与归一化、训练、超参数或模型选择。完整模型全部选定、权重SHA256封存后才由独立Benchmark入口读取测试参考。小规模Benchmark不用于修改已冻结的完整实验方案。

## 运行环境

WSL Ubuntu22.04；OpenFOAM v2606；现有PyTorch2.9.1+ROCm7.2.1。实际测试确认880M可运行前向、反向和Adam。所需进程环境为 `HSA_ENABLE_DXG_DETECTION=1` 和ROCDXG/DXCore库路径；入口在导入Torch前设置这些变量，无需改全局配置或重新安装Torch。

GPU配置依据：https://github.com/ROCm/librocdxg 。探测证据在 `automation/multi_re/inspection/gpu_probe.json`。未检测到GPU时训练明确失败，不悄悄改用CPU。

训练/推断沿用原Torch环境的NumPy1.26.4；CFD、正式绘图和PDF检查使用独立automation环境，其中NumPy2.2.6、Matplotlib3.10.9、PyMuPDF1.28.2。两个环境保持独立，精确版本见 `inspection/torch_runtime.json` 与 `inspection/plot_runtime.json`。新增代码没有修改原Torch安装。

OpenFOAM仍然默认串行、单进程单核、低优先级、子进程4GiB地址空间限制。Torch单GPU、CPU两线程、批量4096；CFD与GPU训练可能重叠，始终只运行一份高分辨率CFD。

## 五个统一入口

在WSL执行：

```bash
cd /home/han123/CFD_AI
source /home/han123/OpenFOAM/.venv/bin/activate

# 已有源工况必须先完成。默认都是小规模流程。
python3 scripts/prepare_multi_re.py --phase pilot
python3 scripts/train_multi_re.py --phase pilot --resume
python3 scripts/benchmark_multi_re.py --phase pilot
python3 scripts/evaluate_multi_re.py --phase pilot
python3 scripts/plot_multi_re.py --phase pilot
```

完整数据完成、小规模流程审核通过后：

```bash
python3 scripts/prepare_multi_re.py --phase full
python3 scripts/train_multi_re.py --phase full --experiment two --resume
python3 scripts/train_multi_re.py --phase full --experiment four --resume
python3 scripts/train_multi_re.py --phase full --experiment six --resume
# 全部三份模型封存后才开始完整Benchmark。
python3 scripts/benchmark_multi_re.py --phase full
python3 scripts/evaluate_multi_re.py --phase full
python3 scripts/plot_multi_re.py --phase full
```

训练工况数量对照采用嵌套集合：2个为100/1000，4个为100/400/800/1000，6个为全部训练Re。相同网络、固定种子20261121、初始学习率0.001、余弦衰减、最多1800轮、验证间隔5轮、早停300轮，最佳模型由Re300损失决定。训练工况越多总数据和每轮更新次数越多，结果需要结合计算量解释。

`--resume`只从同配置的最近完整检查点继续，配置不一致则拒绝。已选定模型返回验证过的现有记录，不重训；Benchmark模型封存后若权重改变，则拒绝覆盖测试结果。原有Re100模型仅作为历史单工况基准，不重新训练。

## 缺失CFD的入口

```bash
cd /home/han123/CFD_AI/automation
source /usr/lib/openfoam/openfoam2606/etc/bashrc
.venv/bin/python run_study.py --config config/multi_re_20261121/pilot_cfd.yaml --resume
# 小规模流程确认后再运行完整缺失工况
.venv/bin/python run_study.py --config config/multi_re_20261121/extended_cfd.yaml --resume
```

两份配置使用新study目录，不会修改 `runs/expanded_gamg`。达到最大时长但没有达到稳态会明确失败并停止批次，不能将该工况当作已完成训练参考。

## 文件与新实验

研究方案为 `automation/multi_re/protocol.json`，CFD配置位于 `automation/config/multi_re_20261121/`。

- `data/multi_re/stage2_20261121`：每Re共同采样CSV、NPZ、源文件SHA256及压力偏移。
- `models/multi_re/stage2_20261121/<实验>`：配置、归一化参数、最佳权重、续训快照、验证选择记录。
- `results/multi_re/stage2_20261121/training`：每轮训练与实际验证损失、状态。
- 同级 `interpolation`、`extrapolation`：各测试Re的字段、中心线、原生网格指标。
- 同级 `comparison`：原模型对照、模型封存记录、汇总指标与独立复算验证。
- 同级 `figures`：PDF/SVG/600dpi PNG/TIFF、绘图源数据快照及QA。

不覆盖已发布结果的新重复实验可给所有入口增加相同的 `--run-id repeat_01`，会使用独立的数据、模型、结果目录。自定义方案可增加 `--protocol /绝对路径/新方案.json`；需保持训练、验证、Benchmark的Re集合不重叠，并为新方案使用新run-id。固定方案文件不应在已经创建数据或选定模型后修改。

## 指标、物理诊断与解释

每个Re分别计算u/v/p的MAE、RMSE、相对L2及R²，并报告速度向量整体差异。插值与外推单独归类。压力相对误差使用零均值压力；Benchmark无随机空间点划分。

连续性为 `du/dx+dv/dy`，有符号涡量为 `dv/dx-du/dy`。在相同100×100网格采用共同中心差分；连续性统计固定排除两单元边框，10000点保留9216点，图中灰色区域明确显示。包含插值、空间差分及网络导数误差，不是OpenFOAM的原生代数残差。

本阶段每个新模型使用一个固定训练种子，不虚构种子方差、置信区间或显著性。Re=UL/nu且U/L固定，Re和nu完全关联，不能从这些实验单独分离二者的因果影响。已有单工况模型使用较粗训练数据和不同历史训练过程，比较时明确这些差异。

插值/外推分组标签按多Re实验的训练范围定义。旧Re100模型没有Re输入，在未知Re下的结果均是固定模型直接迁移，用作历史基准，不将它描述为学会了Re插值。

绘图先记录科学问题和显示规则，再绘制全部共同采样数据；原生CFD数据仍保留。图像需经过面板对齐、字号、PDF碰撞和人工逐面板检查。没有足够证据时，误差应如实保留并报告，不以视觉相似代替物理可信度。

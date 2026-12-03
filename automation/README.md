# CFD-AutoLab 自动化实验系统

## 图组最终交付（2026-11-20）

图1—15与图10的两张补充图已完成；时间步六支均达稳态。
AI图使用已有Re100模型直接迁移，模型没有Re输入，没有重新训练。
完整方法、局限、目录与重绘命令见 `validation/timestep_sensitivity/最终完成说明.txt`。
最终逐项审计见同目录 `goal_completion_audit.json`。旧文档中的阶段进度属于历史快照。
时间步判据只对最小时间边界使用1e-9浮点容差，变化率仍严格小于1e-5；14项测试全部通过。

## 扩展计算与完整研究汇总

新增 `config/expanded_gamg.yaml` 使用经短段交叉验证的 GAMG 压力求解，最终绝对容差仍为 1e-9。
同一时间仍只运行一个工况、一个 CPU；不使用 MPI。

```bash
cd ~/CFD_AI/automation
source /usr/lib/openfoam/openfoam2606/etc/bashrc
.venv/bin/python run_study.py --config config/expanded_gamg.yaml --resume
.venv/bin/python summarize_study.py --config config/expanded_gamg.yaml
```

新调度器在批次结束时也会自动调用汇总。汇总脚本只处理已稳态完成的工况，未完成项明确列出。
报告位于 `runs/expanded_gamg/analysis/REPORT.md`；`study_summary.csv/json` 包括误差、主涡中心、涡量指标、Co、耗时；
`reynolds_comparison.png` 对比每个 Re 的最细已完成网格，使用一致的速度及涡量色标。
各工况另有 `streamfunction.csv/png` 与 `vortices.json`。流函数由单元中心涡量插值至顶点，求解零壁面流函数的离散 Poisson 方程；
主涡位置采用局部二次拟合，次级极值只作为候选。制造解测试验证离散 Poisson 求解与重建的二阶误差趋势。
续算输出检查点考虑 OpenFOAM 在 `uniform/time` 中保存的累计步数，允许末段长度或步数改变。
`validation/pressure_solver_v2/result.json` 保存实际 PCG/GAMG 短段对比。
复用工况与数值方法变化在各自 `status.json` 的 `reused_from`、`numerics_history` 中留痕。
之前的 `runs/expanded` 保留中断时进度；当前完整扩展批次为 `expanded_gamg`。
默认初始化策略为 `coarse_steady`：对同一 study、同一 Re，若已有更粗且已稳态的网格，则用
`mapFields -consistent -sourceTime latestTime -mapMethod cellPointInterpolate` 映射为新网格的初值。
目标算例仍从 t=0 独立演化，至少经过 10 个对流时间并满足连续 3 次稳态检查；这个时间表示从该初值继续松弛的时长。
每个 Re 最粗网格从静止开始，不跨 Re 混用初值。显式设置顶层 `initialization: rest` 可强制所有网格从静止开始。
场映射只写入新算例的 `0/U`、`0/p`，源算例只读；实际验证记录在 `validation/mapping_v2/result.json`。
若工况未达到稳态，批次退出码为 2，并停止后续工况，不会继续用未收敛结果初始化细网格。
读取保存时刻时容许时间目录名中的浮点尾差；14 项测试覆盖续算索引、目录名尾差、未收敛停止批次等情形。
GAMG 官方说明 https://doc.openfoam.com/2212/tools/processing/numerics/solvers/multigrid/rtm/GAMG/ ，
场映射说明 https://www.openfoam.com/documentation/user-guide/4-mesh-generation-and-conversion/4.6-mapping-fields-between-different-geometries 。

安装位置为 WSL Ubuntu-22.04 的 `/home/han123/CFD_AI/automation`。
所有计算、日志、导出、图像和独立 Python 环境均在本目录。原有 `cases`、`data`、`models`、`results`、`scripts` 不写入。

## 在 WSL 中运行

```bash
cd ~/CFD_AI/automation
source /usr/lib/openfoam/openfoam2606/etc/bashrc
# 已创建专用环境，不需要激活/修改 Torch 环境
.venv/bin/python run_study.py --config config/trial.yaml --dry-run
.venv/bin/python run_study.py --config config/trial.yaml --resume
```

新安装可执行 `python3 -m venv .venv` 与 `.venv/bin/pip install -r requirements.txt`。
不要在 Windows Python 中直接运行此 Linux 调度器。

默认配置仅 Re=100、100×100，U=L=1，自动计算 nu=U*L/Re=0.01 m²/s。
完整新运行不需要 `--resume`。同名目录已存在时不会覆盖；`--resume` 仅允许完全相同的配置，跳过已完成工况，从最后写出的时间续算。改变参数需另设 `study` 名称。
配置数值、重复工况、单元上限会在创建工况前检查。`--dry-run` 不创建工况。

```bash
# 先检查试运行的 status.json、exports/metrics.json、ghia.png
# 扩展批次已完成；以下为配置检查和新研究的示例命令
.venv/bin/python run_study.py --config config/expanded.yaml --dry-run
.venv/bin/python run_study.py --config config/expanded.yaml
# 重新汇总已有结果，不重新求解
.venv/bin/python run_study.py --config config/trial.yaml --analyze-only
# 原始文件校验与测试
.venv/bin/python verify_originals.py
.venv/bin/python -m unittest discover -s tests -v
```

## 文件与流程

* `config/` 为试运行和扩展配置。`experiments[].Re` 与 `meshes` 控制工况组合，网格为 N×N×1。
* `templates/cavity/` 从现有基准仅复制 0/U、0/p、transportProperties 与四份 system 字典，不复制旧时间目录、polyMesh 或日志。生成器只修改新工况副本，模板不变。
* `run_study.py` 负责校验、全局锁、资源控制、串行调度、检查点、状态与错误处理。
* `core/foam.py` 生成方腔几何与物性，读取严格 ASCII 内部场；`core/analysis.py` 导出、比较与绘图，不需要 ParaView GUI、Torch 或 SciPy。
* `runs/<study>/Re100_N100/` 保存完整新算例；`logs/` 保存每次命令的独立日志；`status.json` 原子更新。`inspection/` 保存原始 947 个文件的 SHA-256 清单与检查记录。

执行顺序为复制干净模板 → nu 与网格配置 → blockMesh → checkMesh（必须出现 Mesh OK）→ 分段 icoFoam → writeCellCentres → vorticity → CSV/图像 → 网格汇总。
状态为 created、meshing、solving、postprocessing、completed、not_converged、failed 或 interrupted。
退出码 0 表示所有工况达到稳态并完成；1 表示失败；2 表示存在未收敛工况；130 表示手动中断。Ctrl+C 会终止当前子进程组并保留结果。
失败后批次立即停止。状态及日志保留，不自动删除失败工况。进程异常死亡后锁会自动释放，可能残留 solving 状态，使用相同配置 `--resume` 恢复。

## 时间步与稳态

v2606 icoFoam 使用固定时间步，不能依赖 controlDict 的 adjustTimeStep 自动调整。
本系统取 `min(delta_t_max, target_co*L/(N*U))`，再向下调整使每个检查点为整数步。
运行中读取 Courant 日志，超过 `abort_co` 中止。target_co 只是按顶盖速度估计，实际 Co 由日志监控。
`solver.max_time`、`checkpoint_interval` 和 `steady.min_time` 均以对流时间 L/U 为单位；`delta_t_max` 的单位是秒。

稳态指标为 `||U_new-U_old||₂ / ||U_new||₂ / (Δt*U_lid/L)`，对全部单元与三个速度分量计算。
默认至少达到 tU/L=10，指标连续 3 个检查点小于 1e-5 才停止。
达到最大时间但未通过则标记 not_converged，仍导出并在图上标注 steady=False，网格比较自动排除。
这是全场速度准稳态判据，不能替代质量守恒检查和物理判断；压力线性求解残差保留在日志中。
各步线性求解容差在副本中收紧至 1e-9，避免稳态变化被线性误差掩盖。

## 资源与保护

全目录只允许一个调度器（Linux flock），不同 study 同时启动也会拒绝。每个求解任务单进程、单核、低优先级。
默认每个子进程限制 4096 MiB 虚拟地址空间，单工况墙钟限时 3600 秒；重启时累计已记录耗时。
每个检查点前检查剩余空间，默认至少 2 GiB；单网格上限 90000 单元。没有使用 MPI，不同时运行高分辨率工况。
手动启动的外部 OpenFOAM 进程不受本锁管理。内存限制针对 OpenFOAM 子进程，并非整个 WSL；未改变 WSL 全局配置。
仅追加时间结果和日志，不清理历史数据。强制断电可能使最后检查点后少量耗时未记录。

## 导出与比较

`exports/fullfield.csv` 每个单元一行，列为 x,y,z,u,v,w,p_kinematic,omega_z,Re,nu,time，均为有量纲值。
压力是 icoFoam 的运动学压力 p/rho，单位 m²/s²；涡量 omega_z 单位 s⁻¹，来自 OpenFOAM `vorticity`，不是速度模。
通过 `writeCellCentres` 的 C 场排序，不假设求解器的内部单元顺序。
中心线在相邻单元中心之间线性插值，偶数网格使用中线两侧单元；添加精确壁面速度端点。
`vertical_centerline.csv` 是 x/L=0.5 的 u/U 随 y/L；`horizontal_centerline.csv` 是 y/L=0.5 的 v/U 随 x/L。
`ghiau_comparison.csv`、`ghiav_comparison.csv` 逐点列出基准、插值预测和是否计入统计；`metrics.json` 含 MAE/RMSE/相对 L2 与涡量极值/RMS。
`fields.png` 含速度/流线、压力、有符号涡量；`ghia.png` 含两条中心线；`convergence.png` 含稳态历史。

`analysis/mesh_comparison.json`、CSV 与 `mesh_Re*.png` 比较相同 Re 的相邻已稳态网格。
细网格插值到粗网格中心，不外推。比较全场速度、减去各自均值的压力、涡量及两条中心线相对 L2。
只有一张网格时 comparisons 为空，不能宣称网格无关性；第一版没有 GCI 或 Richardson 外推。
仅支持二维、均匀、正交、单块方腔。扩展到其他几何、非均匀网格或并行结果需另行实现。
旧训练脚本固定要求 2500 行，并写原 data/models/results，不能直接用于新 10000 行导出；本系统不会调用它们。
现有脚本的输入列、网络结构及写入位置已整理到 `inspection/script_review.md`。已有模型只输入 `(x,y)`，多 Re 数据集需要单独设计模型输入与划分策略。

## Ghia 数据来源

Ghia, U., Ghia, K. N., Shin, C. T. (1982), *High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method*, JCP 48, 387–411. DOI: https://doi.org/10.1016/0021-9991(82)90058-4 。
本目录固定保存社区转录的 Table I/II 原始文件，首次获取于 2026-11-19，不在求解过程中下载：

* https://gist.githubusercontent.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219/raw/3694c1ae997e670098fb1f186bee3bd122ab236f/ghiau.txt
* https://gist.githubusercontent.com/Chaztikov/efbbd7cdbb28d4ad30fd2f7405a0d1a3/raw/95e8a0f876c05d846775a10d2665828d5a99a7bb/ghiav.txt

仅支持这些表的 Re=100/400/1000 列，其余 Re 仍导出 CFD 曲线但不虚构基准数据。
按转录文件的疑点注释，Re=400 的 v(x=0.9063) 不计入误差，保留在逐点 CSV 并用空心标记画出。未擅自修正数据。
转录数据未逐项与论文扫描表核验，正式论文使用前应核对原表。
官方流程参考 https://www.openfoam.com/documentation/tutorial-guide/2-incompressible-flow/2.1-lid-driven-cavity-flow 与 https://doc.openfoam.com/2212/tools/post-processing/function-objects/field/vorticity/ 。

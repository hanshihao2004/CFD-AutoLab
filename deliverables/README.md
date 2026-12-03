# CFD-AutoLab 第一版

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
# 人工确认后才执行更大批次；本次开发未启动 expanded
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

## Ghia 数据来源

Ghia, U., Ghia, K. N., Shin, C. T. (1982), *High-Re solutions for incompressible flow using the Navier–Stokes equations and a multigrid method*, JCP 48, 387–411. DOI: https://doi.org/10.1016/0021-9991(82)90058-4 。
本目录固定保存社区转录的 Table I/II 原始文件，首次获取于 2026-11-19，不在求解过程中下载：

* https://gist.githubusercontent.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219/raw/3694c1ae997e670098fb1f186bee3bd122ab236f/ghiau.txt
* https://gist.githubusercontent.com/Chaztikov/efbbd7cdbb28d4ad30fd2f7405a0d1a3/raw/95e8a0f876c05d846775a10d2665828d5a99a7bb/ghiav.txt

仅支持这些表的 Re=100/400/1000 列，其余 Re 仍导出 CFD 曲线但不虚构基准数据。
按转录文件的疑点注释，Re=400 的 v(x=0.9063) 不计入误差，保留在逐点 CSV 并用空心标记画出。未擅自修正数据。
转录数据未逐项与论文扫描表核验，正式论文使用前应核对原表。
官方流程参考 https://www.openfoam.com/documentation/tutorial-guide/2-incompressible-flow/2.1-lid-driven-cavity-flow 与 https://doc.openfoam.com/2212/tools/post-processing/function-objects/field/vorticity/ 。

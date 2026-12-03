# CFD-AutoLab 试运行报告

2026-11-19，在 WSL Ubuntu-22.04 / OpenFOAM v2606 实际运行完成。

安装目录 `/home/han123/CFD_AI/automation`，现有 CFD_AI 的 947 个文件均通过开发前后 SHA-256 核对，内容没有变化。
专用 .venv 位于 automation 内，未改动原有 Torch/Python 环境。

| 项目 | 实测结果 |
|---|---|
| 工况 | Re=100，100×100×1 |
| 顶盖速度 / 方腔边长 | 1 m/s / 1 m |
| 运动黏度 | 0.01 m²/s |
| checkMesh | Mesh OK |
| 时间步 | 0.002 s，串行单核 |
| 达到稳态时刻 | t=22 s |
| 最后速度变化率 | 3.16167e-06 |
| 连续通过次数 | 3，阈值 1e-5 |
| 最大 Courant 数 | 0.193903 |
| 求解与后处理墙钟耗时 | 约 219.9 秒 |
| 全场 CSV | 10000 行，所有数值有限 |
| 中心线 CSV | 每条 102 个点，含壁面端点 |
| Ghia u(y) 相对 L2 | 0.4587% |
| Ghia v(x) 相对 L2 | 3.4865% |
| 内部涡量与独立中心差分核对 | 最大差 5e-11 s⁻¹ |
| 自动测试 | 9 项通过 |

已实际执行模板复制、blockMesh、checkMesh、icoFoam、稳态停止、writeCellCentres、vorticity、CSV 导出、Ghia 对比和绘图。
--resume 已验证能跳过已完成工况。测试覆盖字段排序、偶数网格中心线、超时/命令失败、Co 中止、资源校验、全局锁、合成网格比较与非稳态排除。

本次只有一张实际网格，因此尚未得到实际网格收敛结论。多网格比较用合成线性场验证，Re=400/1000 仅提供配置，未启动。
Ghia 使用固定版本的社区转录文件，尚未逐项核对原论文扫描表；数值误差表示对此转录表的比较。
速度准稳态不等同于完整物理验证，正式研究仍需多网格检查。

初次运行中监控器将 OpenFOAM 的正常 trapFpe 提示误判为异常；该问题已修复并加入回归测试。原始日志与 previous_errors 保留，最终状态 completed，未重新覆盖已有数据。
涡量图使用以零为中心的对称对数色标，使壁角极值与内部结构均可辨认，CSV 保存未变换的原始涡量。

## WSL 运行命令

```bash
cd ~/CFD_AI/automation
source /usr/lib/openfoam/openfoam2606/etc/bashrc
.venv/bin/python run_study.py --config config/trial.yaml --resume
```

全部脚本、配置及细节见 README.md。`runs/trial_Re100/result.json` 为最终批次结论，`failure.json` 为首次尝试留下的历史失败记录。

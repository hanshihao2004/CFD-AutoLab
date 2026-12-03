# CFD-AutoLab

方腔流自动化与多Reynolds数DNN代理模型实验归档，面向WSL、OpenFOAM和PyTorch/ROCm。

## 已完成的实验

- 第一阶段：Re=100/400/1000、多网格CFD、Ghia基准对比、时间步敏感性与原Re100模型直接迁移评估。
- 第二阶段：Re=100/200/400/600/800/1000训练，Re=300整工况验证，Re=500/700插值测试，Re=1200外推测试；2/4/6工况对照与旧模型基准。
- 六工况模型在500/700/1200上的速度整体相对L2误差分别为1.84%、1.82%、3.39%（共同100×100采样）。连续性残差仍高于CFD，不能据此宣称严格质量守恒。
- 原始947个文件和先前123个自动化源文件/结果摘要校验未变；完整阶段78项完成检查通过。每个模型仅一个训练种子。

## 阅读与运行

- [第二阶段报告](deliverables/phase2_multi_re/阶段研究报告.md)
- [完整结果图册，13页](deliverables/phase2_multi_re/多Re代理模型完整结果图册.pdf)
- [第一阶段图1至15及补充图](deliverables/full_figure_suite/CFD-AutoLab图1至图15完整汇总.pdf)
- [WSL运行说明与命令](automation/multi_re/README.md)
- [最终指标CSV](deliverables/phase2_multi_re/full_metrics.csv)

代码、配置、模型及可浏览结果位于本仓库。全部原生CFD时间目录、日志、数据和所有历史交付文件位于私有Release的分卷快照。未上传Python虚拟环境或运行缓存。恢复完整数据后，再按运行说明设置CFD_AI_ROOT或使用原项目路径。

## 完整归档

Release标签：`archive-2026-12-03`。下载其中所有分卷和archive_manifest.json，使用`tools/restore_archives.py`校验并合并。`cfd-ai-snapshot.tar.gz`保存CFD_AI完整实验文件；`all-deliverables.tar.gz`保存此前所有交付文件，包括原始ZIP与完整分辨率图像。可浏览文件的筛选不影响Release完整快照。

本仓库为私有研究归档，未另行授予开源许可。所有误差、压力参考处理、采样规则与物理诊断局限以研究报告为准。

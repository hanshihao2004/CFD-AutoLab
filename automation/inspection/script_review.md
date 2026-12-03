# 现有 Python 脚本检查

只读取了现有脚本，没有执行训练、数据预处理或预测脚本。

* `scripts/prepare_data.py` 读取 `data/fullfield_t15.csv`，固定检查 2500 行；输入为 `Points:0, Points:1`，目标为 `U:0, U:1, p`。先随机划分 80/20，再用训练集统计量标准化，写入原 `data/processed_Re100.npz`。
* `scripts/train_dnn.py` 读取上述 NPZ，从其中训练集再划出验证集；MLP 输入 2 维、输出 3 维，四层 128 单元隐藏层，ReLU、Adam、最大 2000 epochs、early stopping。其保存路径固定为原 `models/dnn_Re100.pth` 和原 `results/`。使用 PyTorch 的 cuda 接口访问 ROCm，与用户现有 AMD 环境一致。
* `scripts/plot_predictions.py` 加载原模型与标准化数据，以 `(x,y)` 预测 `(u,v,p)`，输出至原 `results/`。没有将 Reynolds 数作为模型输入。
* `data/compare_steady.py` 比较 8/9/10 时刻的中心线，依赖 `vtkValidPointMask` 与 `arc_length`；文件中比较逻辑重复出现。
* `data/compare_fullfield.py` 比较 14/15 时刻的全场，固定要求 2500 行与对应 Time 列，计算速度及压力场差异。

新自动化的全场列 `x,y,u,v,p_kinematic` 分别对应旧 CSV 的 `Points:0,Points:1,U:0,U:1,p`。
旧脚本的固定 2500 行与固定读写路径使它们不能直接用于新网格；本系统没有调用这些脚本，也没有将新 CSV 写入旧数据位置。
新增的 `Re,nu,omega_z,time` 是实验元数据和派生量。已有只输入 `(x,y)` 的单 Re 模型不能把多 Re 数据简单混合后直接使用；后续多工况模型需要显式处理 Re 与训练/测试划分。
本轮交付范围为 CFD 自动化与数值分析，未改写或重新训练原有模型。

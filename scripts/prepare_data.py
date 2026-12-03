
import numpy as np
import pandas as pd
from pathlib import Path

# 项目路径
ROOT = Path.home() / "CFD_AI"
DATA_FILE = ROOT / "data" / "fullfield_t15.csv"

# 读取数据
df = pd.read_csv(DATA_FILE)

# 提取输入和输出
X = df[["Points:0", "Points:1"]].to_numpy(dtype=np.float32)
Y = df[["U:0", "U:1", "p"]].to_numpy(dtype=np.float32)

# 数据有效性检查
assert np.isfinite(X).all(), "坐标存在无效值"
assert np.isfinite(Y).all(), "物理量存在无效值"
assert len(X) == 2500, f"数据数量异常：{len(X)}"

# 随机划分训练集和测试集
rng = np.random.default_rng(42)
indices = rng.permutation(len(X))

n_train = int(0.8 * len(X))
train_idx = indices[:n_train]
test_idx = indices[n_train:]

X_train, X_test = X[train_idx], X[test_idx]
Y_train, Y_test = Y[train_idx], Y[test_idx]

# 标准化：只使用训练集计算均值和标准差
x_mean = X_train.mean(axis=0)
x_std = X_train.std(axis=0)

y_mean = Y_train.mean(axis=0)
y_std = Y_train.std(axis=0)

X_train_norm = (X_train - x_mean) / x_std
X_test_norm = (X_test - x_mean) / x_std

Y_train_norm = (Y_train - y_mean) / y_std
Y_test_norm = (Y_test - y_mean) / y_std

# 保存处理后的数据
output_file = ROOT / "data" / "processed_Re100.npz"

np.savez_compressed(
    output_file,
    X_train=X_train_norm,
    Y_train=Y_train_norm,
    X_test=X_test_norm,
    Y_test=Y_test_norm,
    X_test_raw=X_test,
    Y_test_raw=Y_test,
    x_mean=x_mean,
    x_std=x_std,
    y_mean=y_mean,
    y_std=y_std
)

print("========== 数据处理完成 ==========")
print("原始数据量:", len(X))
print("训练集:", len(X_train))
print("测试集:", len(X_test))

print("\n输入变量: x, y")
print("输出变量: u, v, p")

print("\n输入均值:", x_mean)
print("输入标准差:", x_std)

print("\n输出均值:", y_mean)
print("输出标准差:", y_std)

print("\n保存位置:", output_file)

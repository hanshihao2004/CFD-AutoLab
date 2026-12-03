
import pandas as pd
import numpy as np

def load_data(filename):
    df = pd.read_csv(filename)

    # 只保留有效数据点
    df = df[df["vtkValidPointMask"] == 1]
    df = df.sort_values("arc_length")

    # 提取坐标和速度
    s = df["arc_length"].to_numpy()
    U = df[["U:0", "U:1"]].to_numpy()

    return s, U


times = [8, 9, 10]
data = {}

for t in times:
    data[t] = load_data(f"U_centerline_t{t}.csv")

for t1, t2 in [(8, 9), (9, 10)]:

    s1, U1 = data[t1]
    s2, U2 = data[t2]

    if len(s1) != len(s2) or not np.allclose(s1, s2):
        raise ValueError("不同时间的数据坐标不一致")

    diff = U2 - U1

    # 速度差异的 RMS
    rms = np.sqrt(np.mean(np.sum(diff**2, axis=1)))

    # 相对 L2 误差
    reference = np.sqrt(np.sum(U2**2))
    relative_error = np.linalg.norm(diff) / reference

    # 最大局部速度差异
    max_diff = np.max(np.linalg.norm(diff, axis=1))

    print(f"\nt={t1} -> t={t2}")
    print(f"RMS difference: {rms:.8e}")
    print(f"Relative L2 error: {relative_error:.8e}")
    print(f"Maximum difference: {max_diff:.8e}")

import pandas as pd
import numpy as np

def load_data(filename):
    df = pd.read_csv(filename)

    # 只保留有效数据点
    df = df[df["vtkValidPointMask"] == 1]
    df = df.sort_values("arc_length")

    # 提取坐标和速度
    s = df["arc_length"].to_numpy()
    U = df[["U:0", "U:1"]].to_numpy()

    return s, U


times = [8, 9, 10]
data = {}

for t in times:
    data[t] = load_data(f"U_centerline_t{t}.csv")

for t1, t2 in [(8, 9), (9, 10)]:

    s1, U1 = data[t1]
    s2, U2 = data[t2]

    if len(s1) != len(s2) or not np.allclose(s1, s2):
        raise ValueError("不同时间的数据坐标不一致")

    diff = U2 - U1

    # 速度差异的 RMS
    rms = np.sqrt(np.mean(np.sum(diff**2, axis=1)))

    # 相对 L2 误差
    reference = np.sqrt(np.sum(U2**2))
    relative_error = np.linalg.norm(diff) / reference

    # 最大局部速度差异
    max_diff = np.max(np.linalg.norm(diff, axis=1))

    print(f"\nt={t1} -> t={t2}")
    print(f"RMS difference: {rms:.8e}")
    print(f"Relative L2 error: {relative_error:.8e}")
    print(f"Maximum difference: {max_diff:.8e}")

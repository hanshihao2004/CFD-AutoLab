
import pandas as pd
import numpy as np

def load_field(t):
    df = pd.read_csv(f"field_t{t}.csv")

    assert len(df) == 2500, f"t={t} 数据点数量异常"
    assert np.all(df["Time"] == t), f"t={t} 时间列异常"

    U = df[["U:0", "U:1"]].to_numpy()
    p = df["p"].to_numpy()

    return U, p


data = {t: load_field(t) for t in [14, 15]}

for t1, t2 in [(14,15)]:

    U1, p1 = data[t1]
    U2, p2 = data[t2]

    # 速度场
    dU = U2 - U1

    rms = np.sqrt(np.mean(np.sum(dU**2, axis=1)))

    relative_error = (
        np.linalg.norm(dU) / np.linalg.norm(U2)
    )

    max_error = np.max(np.linalg.norm(dU, axis=1))

    # 压力场
    dp = p2 - p1

    pressure_error = (
        np.linalg.norm(dp) / np.linalg.norm(p2)
    )

    print(f"\n========== t={t1} -> t={t2} ==========")
    print(f"Velocity RMS difference: {rms:.8e}")
    print(f"Velocity relative L2 error: {relative_error:.8e}")
    print(f"Maximum velocity difference: {max_error:.8e}")
    print(f"Pressure relative L2 error: {pressure_error:.8e}")

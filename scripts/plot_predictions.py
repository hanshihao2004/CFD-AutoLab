import numpy as np
import pandas as pd
import torch
from torch import nn
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path.home() / "CFD_AI"
DATA_FILE = ROOT / "data" / "fullfield_t15.csv"
PROC_FILE = ROOT / "data" / "processed_Re100.npz"
MODEL_FILE = ROOT / "models" / "dnn_Re100.pth"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# =========================
# 1. 读取全场数据
# =========================
df = pd.read_csv(DATA_FILE)

x = df["Points:0"].to_numpy(dtype=np.float32)
y = df["Points:1"].to_numpy(dtype=np.float32)

u_true = df["U:0"].to_numpy(dtype=np.float32)
v_true = df["U:1"].to_numpy(dtype=np.float32)
p_true = df["p"].to_numpy(dtype=np.float32)

X_raw = np.column_stack([x, y]).astype(np.float32)

# =========================
# 2. 读取标准化参数
# =========================
proc = np.load(PROC_FILE)
x_mean = proc["x_mean"].astype(np.float32)
x_std = proc["x_std"].astype(np.float32)
y_mean = proc["y_mean"].astype(np.float32)
y_std = proc["y_std"].astype(np.float32)

X_norm = (X_raw - x_mean) / x_std

# =========================
# 3. 定义模型
# =========================
class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )

    def forward(self, x):
        return self.network(x)

model = DNN().to(device)

checkpoint = torch.load(MODEL_FILE, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# =========================
# 4. 全场预测
# =========================
with torch.no_grad():
    X_t = torch.from_numpy(X_norm).to(device)
    pred_norm = model(X_t).cpu().numpy()

pred = pred_norm * y_std + y_mean

u_pred = pred[:, 0]
v_pred = pred[:, 1]
p_pred = pred[:, 2]

u_err = np.abs(u_pred - u_true)
v_err = np.abs(v_pred - v_true)
p_err = np.abs(p_pred - p_true)

# =========================
# 5. 打印全场指标
# =========================
def metrics(true, pred, name):
    err = pred - true
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err**2))
    r2 = 1 - np.sum(err**2) / np.sum((true - true.mean())**2)

    print(f"\n{name}")
    print(f"MAE  = {mae:.8e}")
    print(f"RMSE = {rmse:.8e}")
    print(f"R2   = {r2:.8f}")

metrics(u_true, u_pred, "u")
metrics(v_true, v_pred, "v")
metrics(p_true, p_pred, "p")

# =========================
# 6. 绘图函数
# =========================
def make_comparison_plot(x, y, true_val, pred_val, err_val, var_name, out_file):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    levels_true = 60
    levels_err = 60

    # 为了保证 true / pred 使用相同色标范围
    vmin = min(true_val.min(), pred_val.min())
    vmax = max(true_val.max(), pred_val.max())

    c1 = axes[0].tricontourf(x, y, true_val, levels=levels_true, vmin=vmin, vmax=vmax)
    axes[0].set_title(f"{var_name} true")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_aspect("equal")
    fig.colorbar(c1, ax=axes[0])

    c2 = axes[1].tricontourf(x, y, pred_val, levels=levels_true, vmin=vmin, vmax=vmax)
    axes[1].set_title(f"{var_name} predicted")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].set_aspect("equal")
    fig.colorbar(c2, ax=axes[1])

    c3 = axes[2].tricontourf(x, y, err_val, levels=levels_err)
    axes[2].set_title(f"{var_name} absolute error")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("y")
    axes[2].set_aspect("equal")
    fig.colorbar(c3, ax=axes[2])

    fig.tight_layout()
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)

# =========================
# 7. 保存图片
# =========================
make_comparison_plot(x, y, u_true, u_pred, u_err, "u", RESULT_DIR / "u_comparison.png")
make_comparison_plot(x, y, v_true, v_pred, v_err, "v", RESULT_DIR / "v_comparison.png")
make_comparison_plot(x, y, p_true, p_pred, p_err, "p", RESULT_DIR / "p_comparison.png")

# =========================
# 8. 额外保存完整预测数据
# =========================
out_df = pd.DataFrame({
    "x": x,
    "y": y,
    "u_true": u_true,
    "u_pred": u_pred,
    "u_abs_err": u_err,
    "v_true": v_true,
    "v_pred": v_pred,
    "v_abs_err": v_err,
    "p_true": p_true,
    "p_pred": p_pred,
    "p_abs_err": p_err,
})
out_df.to_csv(RESULT_DIR / "fullfield_predictions_Re100.csv", index=False)

print("\n已保存：")
print(RESULT_DIR / "u_comparison.png")
print(RESULT_DIR / "v_comparison.png")
print(RESULT_DIR / "p_comparison.png")
print(RESULT_DIR / "fullfield_predictions_Re100.csv")

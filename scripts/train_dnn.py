
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

# ==============================
# 1. 基础设置
# ==============================

ROOT = Path.home() / "CFD_AI"

DATA_FILE = ROOT / "data" / "processed_Re100.npz"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

# AMD ROCm 使用 PyTorch 的 cuda 接口
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("PyTorch:", torch.__version__)
print("HIP:", torch.version.hip)
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==============================
# 2. 加载数据
# ==============================

data = np.load(DATA_FILE)

X_train_all = data["X_train"].astype(np.float32)
Y_train_all = data["Y_train"].astype(np.float32)

X_test = data["X_test"].astype(np.float32)
Y_test = data["Y_test"].astype(np.float32)

X_test_raw = data["X_test_raw"]
Y_test_raw = data["Y_test_raw"]

x_mean = data["x_mean"]
x_std = data["x_std"]
y_mean = data["y_mean"]
y_std = data["y_std"]

# 从原训练集中划分验证集
indices = np.random.permutation(len(X_train_all))
n_val = int(0.1 * len(indices))

val_idx = indices[:n_val]
train_idx = indices[n_val:]

X_train = X_train_all[train_idx]
Y_train = Y_train_all[train_idx]

X_val = X_train_all[val_idx]
Y_val = Y_train_all[val_idx]

print("\n训练集:", X_train.shape)
print("验证集:", X_val.shape)
print("测试集:", X_test.shape)


# ==============================
# 3. 转换为 PyTorch Tensor
# ==============================

train_dataset = TensorDataset(
    torch.from_numpy(X_train),
    torch.from_numpy(Y_train)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True,
    num_workers=0
)

X_val_t = torch.from_numpy(X_val).to(device)
Y_val_t = torch.from_numpy(Y_val).to(device)


# ==============================
# 4. 建立 DNN
# ==============================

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

print("\n模型结构:")
print(model)

print(
    "参数总量:",
    sum(p.numel() for p in model.parameters())
)


# ==============================
# 5. 设置训练参数
# ==============================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

MAX_EPOCHS = 2000
PATIENCE = 150

best_val_loss = float("inf")
best_state = None
wait = 0

history = []


# ==============================
# 6. 开始训练
# ==============================

print("\n========== 开始训练 ==========")

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    train_total = 0.0

    for xb, yb in train_loader:

        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()

        prediction = model(xb)

        loss = criterion(prediction, yb)

        loss.backward()

        optimizer.step()

        train_total += loss.item() * len(xb)

    train_loss = train_total / len(train_dataset)

    # 验证
    model.eval()

    with torch.no_grad():

        val_prediction = model(X_val_t)

        val_loss = criterion(
            val_prediction,
            Y_val_t
        ).item()

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss
    })

    # 保存最佳模型
    if val_loss < best_val_loss - 1e-8:

        best_val_loss = val_loss

        best_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

        wait = 0

    else:
        wait += 1

    if epoch % 100 == 0 or epoch == 1:

        print(
            f"Epoch {epoch:4d} | "
            f"Train Loss: {train_loss:.8e} | "
            f"Val Loss: {val_loss:.8e}"
        )

    if wait >= PATIENCE:
        print("\nEarly stopping!")
        break


# ==============================
# 7. 保存模型
# ==============================

model.load_state_dict(best_state)

model_path = MODEL_DIR / "dnn_Re100.pth"

torch.save(
    {
        "model_state_dict": best_state,
        "x_mean": torch.tensor(x_mean),
        "x_std": torch.tensor(x_std),
        "y_mean": torch.tensor(y_mean),
        "y_std": torch.tensor(y_std),
        "hidden_dim": 128,
        "num_hidden_layers": 4
    },
    model_path
)

pd.DataFrame(history).to_csv(
    RESULT_DIR / "training_history.csv",
    index=False
)


# ==============================
# 8. 测试集预测
# ==============================

model.eval()

with torch.no_grad():

    X_test_t = torch.from_numpy(X_test).to(device)

    pred_norm = model(X_test_t).cpu().numpy()

# 反标准化
Y_pred = pred_norm * y_std + y_mean

Y_true = Y_test_raw

names = ["u", "v", "p"]

print("\n========== 测试集结果 ==========")

for i, name in enumerate(names):

    error = Y_pred[:, i] - Y_true[:, i]

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))

    r2 = 1 - (
        np.sum(error ** 2) /
        np.sum((Y_true[:, i] - Y_true[:, i].mean()) ** 2)
    )

    print(f"\n{name}:")
    print(f"MAE  = {mae:.8e}")
    print(f"RMSE = {rmse:.8e}")
    print(f"R2   = {r2:.8f}")


# ==============================
# 9. 保存预测结果
# ==============================

result = pd.DataFrame({

    "x": X_test_raw[:, 0],
    "y": X_test_raw[:, 1],

    "u_true": Y_true[:, 0],
    "v_true": Y_true[:, 1],
    "p_true": Y_true[:, 2],

    "u_pred": Y_pred[:, 0],
    "v_pred": Y_pred[:, 1],
    "p_pred": Y_pred[:, 2]
})

result.to_csv(
    RESULT_DIR / "predictions_Re100.csv",
    index=False
)

print("\n========== 训练完成 ==========")
print("模型:", model_path)
print("训练记录:", RESULT_DIR / "training_history.csv")
print("预测数据:", RESULT_DIR / "predictions_Re100.csv")

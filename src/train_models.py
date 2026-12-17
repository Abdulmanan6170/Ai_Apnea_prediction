import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TemporalCNN(nn.Module):
    def __init__(self, input_length):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        z = self.net(x.unsqueeze(1)).squeeze(-1)
        return self.head(z).squeeze(-1)


def train_baseline(train, val, test):
    scaler = StandardScaler()
    xtr = scaler.fit_transform(train["x"])
    xv = scaler.transform(val["x"])
    xt = scaler.transform(test["x"])
    clf = LogisticRegression(max_iter=500, class_weight="balanced", C=1.0)
    clf.fit(xtr, train["y"])
    return {
        "val": clf.predict_proba(xv)[:, 1],
        "test": clf.predict_proba(xt)[:, 1],
        "model": clf,
        "scaler": scaler,
    }


def train_deep(train, val, test, seed=42, epochs=12, batch_size=256):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xtr = train["x"]
    xv = val["x"]
    xt = test["x"]

    mean = float(xtr.mean())
    std = float(xtr.std())
    std = max(std, 1e-6)
    xtr = (xtr - mean) / std
    xv = (xv - mean) / std
    xt = (xt - mean) / std

    model = TemporalCNN(xtr.shape[1]).to(device)
    pos = float(np.mean(train["y"] == 1))
    pos_weight = torch.tensor(max((1 - pos) / max(pos, 1e-6), 1.0), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    tr_dataset = TensorDataset(torch.from_numpy(xtr), torch.from_numpy(train["y"].astype(np.float32)))
    tr_loader = DataLoader(tr_dataset, batch_size=batch_size, shuffle=True,
                           generator=torch.Generator().manual_seed(seed))

    best_state = None
    best_loss = float("inf")
    patience = 4
    bad = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(xv).to(device)).detach().cpu().numpy()
        val_loss = criterion(torch.from_numpy(val_logits), torch.from_numpy(val["y"].astype(np.float32))).item()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vp = torch.sigmoid(model(torch.from_numpy(xv).to(device))).cpu().numpy()
        tp = torch.sigmoid(model(torch.from_numpy(xt).to(device))).cpu().numpy()
    return {"val": vp, "test": tp, "model": model}

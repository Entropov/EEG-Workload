import torch
from dataset import EEGDataset
from torch.utils.data import DataLoader, TensorDataset
from model.tsception import TSceptionIJCNN 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# load checkpoint (support both saved model objects and plain dicts)
ckpt = torch.load('checkpoints/ts_best_model_93.pth', map_location=device)
net = TSceptionIJCNN(num_classes=3, Chans=10, sampling_rate=250, num_T=32, num_S=16,
                          hidden=16, dropout_rate=0.5, pool=4)
net.load_state_dict(ckpt if isinstance(ckpt, dict) else ckpt.state_dict())
net.to(device)
net.eval()

data = torch.load("dataset/eeg_workload_data_5s.pt")
labels = torch.load("dataset/eeg_workload_labels_5s.pt")

# ensure tensors
if not isinstance(data, torch.Tensor):
    data = torch.tensor(data)
if not isinstance(labels, torch.Tensor):
    labels = torch.tensor(labels, dtype=torch.long)

# try to build dataset with provided EEGDataset, fall back to TensorDataset
try:
    dataset = EEGDataset(data, labels)
except Exception:
    dataset = TensorDataset(data, labels)

loader = DataLoader(dataset, batch_size=64, shuffle=False)

total = 0
correct = 0
with torch.no_grad():
    for xb, yb in loader:
        xb = xb.to(device).float()
        yb = yb.to(device).long()
        out = net(xb)
        preds = out.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)

accuracy = (correct / total) if total else 0.0
print(f'Accuracy: {accuracy * 100:.2f}%')

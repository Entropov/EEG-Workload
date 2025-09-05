from preprocess import load_bdf, preprocess_eeg, down_sampling, slide_window_cut
from model.eegnet import EEGNet
from model.eegbase import EEGNet
from model.tsception import TSceptionIJCNN, TSception
import torch
from torch.utils.data import DataLoader
import torch.optim as optim
from sklearn.model_selection import train_test_split
from dataset import EEGDataset
import swanlab
import argparse

LEARNING_RATE = 0.0005
EPOCHS = 200
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4

# model = EEGNet(nb_classes=3, Chans=10, Samples=1250, kernLength=250, F1=4, D=1, F2=8).cuda(0)
# model = EEGNet().cuda(0)
# model = TSception(num_classes=3, input_size=(1, 10, 1250), sampling_rate=250, num_T=4, num_S=8, hidden=16, dropout_rate=0.5).cuda(0)
model = TSceptionIJCNN(num_classes=3, Chans=10, sampling_rate=250, num_T=32, num_S=16,
                          hidden=16, dropout_rate=0.5, pool=4).cuda(0)

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
criterion = torch.nn.CrossEntropyLoss()
# 添加 ReduceLROnPlateau 学习率调度器
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=5,
)


def train_epoch(epoch=EPOCHS):
    model.train() # 整个函数都处于训练模式
    total_loss = 0
    total_correct = 0
    for batch_idx, (data, target) in enumerate(train_dataloader):
        data, target = data.cuda(0), target.cuda(0)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        total_correct += pred.eq(target.view_as(pred)).sum().item()

    # 每个 epoch 结束时打印一次训练的平均损失和准确率
    avg_loss = total_loss / len(train_dataloader)
    accuracy = 100. * total_correct / len(train_dataloader.dataset)
    print(f"Train Epoch: {epoch} \tAverage Loss: {avg_loss:.6f} \tTrain Accuracy: {total_correct}/{len(train_dataloader.dataset)} ({accuracy:.2f}%)")
    
    # 如果启用SwanLab，记录训练指标
    if args.use_swanlab:
        swanlab.log({
            "train_loss": avg_loss,
            "train_accuracy": accuracy,
        })
    
    

def evaluate(loader, dataset_name="Test"):
    model.eval()
    correct = 0
    test_loss = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.cuda(0), target.cuda(0)
            output = model(data)
            test_loss += criterion(output, target).item() # 累加loss
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    
    test_loss /= len(loader) # 计算平均loss
    accuracy = 100. * correct / len(loader.dataset)
    print(f"{dataset_name} set: Accuracy: {correct}/{len(loader.dataset)} ({accuracy:.2f}%)\tAverage Loss: {test_loss:.6f}\n")

    if args.use_swanlab:
        swanlab.log({
            "test_loss": test_loss,
            "test_accuracy": accuracy,
        })
        
    return test_loss, accuracy

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Workload training")
    parser.add_argument("--use_swanlab", action="store_true", help="是否使用SwanLab进行实验跟踪")
    args = parser.parse_args()
    if args.use_swanlab:
        # 注意：使用前需要先登录 swanlab.login(api_key='your key')
        swanlab.login(api_key='3KuVtC7wNPx5OlHT5us3F')
        run = swanlab.init(
            project="EEG-WORKLOAD",  # 项目名称
            experiment_name="Tsception-allsub",  # 实验名称
              config={
                "learning_rate": LEARNING_RATE,
                "architecture": "Tsception",
                "dataset": "Workload-MATB",
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "weight_decay": WEIGHT_DECAY,
              }
        )

    data = torch.load("dataset/eeg_workload_data_5s.pt")
    labels = torch.load("dataset/eeg_workload_labels_5s.pt")
    
    dataset = EEGDataset(data, labels)
    # 三分割：训练/验证/测试
    train_val_data, test_data = train_test_split(dataset, test_size=0.2, random_state=42)
    train_data,   val_data  = train_test_split(train_val_data, test_size=0.2, random_state=42)
    train_dataloader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_dataloader   = DataLoader(val_data,   batch_size=BATCH_SIZE, shuffle=False)
    test_dataloader  = DataLoader(test_data,  batch_size=BATCH_SIZE, shuffle=False)

    # EarlyStopping 参数
    best_val_loss        = float('inf')
    early_stop_counter   = 0
    EARLY_STOPPING_PATIENCE = 15
    
    for epoch in range(1, EPOCHS + 1):
        train_epoch(epoch)
        # 分别在训练集和测试集上进行评估
        train_loss, train_acc = evaluate(train_dataloader, dataset_name="Train")
        val_loss, val_acc = evaluate(val_dataloader, dataset_name="Validation")
        
        scheduler.step(val_loss)
        
        # EarlyStopping
        if val_loss < best_val_loss:
            best_val_loss      = val_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), "./checkpoints/ts_best_model.pth")
            print(f"==> Saved new best model (val_loss: {val_loss:.6f})")
        else:
            early_stop_counter += 1
            print(f"EarlyStopping counter: {early_stop_counter}/{EARLY_STOPPING_PATIENCE}")
            if early_stop_counter >= EARLY_STOPPING_PATIENCE:
                print("Early stopping triggered. 结束训练。")
                break
    
    # 加载最佳模型，做最终测试评估
    model.load_state_dict(torch.load("./checkpoints/ts_best_model.pth"))
    print("\n--- Final Evaluation on Test Set ---")
    evaluate(test_dataloader, dataset_name="Test")
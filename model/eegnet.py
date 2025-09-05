import torch
from torch import nn
import numpy as np
from sklearn import svm

class MLP(torch.nn.Module):
    """简单的神经网络模型"""
    def __init__(self, input_size, config):
        super(MLP, self).__init__()
        hidden_size1 = config['model']['mlp']['hidden_size1']
        hidden_size2 = config['model']['mlp']['hidden_size2']
        output_size = config['model']['mlp']['output_size']
        
        self.fc1 = torch.nn.Linear(input_size, hidden_size1)
        self.fc2 = torch.nn.Linear(hidden_size1, hidden_size2)
        # self.fc3 = torch.nn.Linear(hidden_size2, output_size)
        # self.fc3 = mup.MuReadout(hidden_size2, output_size)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    

num_classes = 3

# -------- CBAM 模块定义 --------
class CBAM(nn.Module):
    def __init__(self, channels, reduction_ratio=16, kernel_size=3):
        super(CBAM, self).__init__()
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(channels // reduction_ratio, channels)
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=3 // 2)

    def forward(self, x):
        b, c, h, w = x.size()

        # Channel Attention
        avg_pool = torch.mean(x, dim=(2, 3), keepdim=False)
        max_pool = torch.max(torch.max(x, dim=3)[0], dim=2)[0]
        scale = torch.sigmoid(self.channel_mlp(avg_pool) + self.channel_mlp(max_pool)).unsqueeze(2).unsqueeze(3)
        x = x * scale

        # Spatial Attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attention = torch.sigmoid(self.spatial_conv(torch.cat([avg_out, max_out], dim=1)))
        x = x * spatial_attention

        return x

# -------- EEGNet + CBAM --------
class EEGNet(nn.Module):
    def __init__(self):
        super(EEGNet, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 128), stride=(1, 1), padding='same', bias=False),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(),
            nn.Dropout(0.25),
        )
        self.cbam1 = CBAM(16)
        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(10, 1), stride=(1, 1), padding='same', bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.Dropout(0.25),
        )
        self.cbam2 = CBAM(32)
        self.bn2 = nn.BatchNorm2d(32)
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 10), stride=(1, 5), padding=(0, 5)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.Dropout(0.25),
        )
        
        self.pool = nn.AvgPool2d(kernel_size=(1, 20))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3840, 64),
            nn.BatchNorm1d(64),
            # nn.GELU(),
            nn.LeakyReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.cbam1(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = self.cbam2(x)
        x = self.bn2(x)
        # x = self.conv3(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x
    
class EEGSVM:
    """简单的SVM模型"""
    def __init__(self, config):
        kernel = config['model']['svm']['kernel']
        self.model = svm.SVC(kernel=kernel)
    
    def fit(self, X, y):
        self.model.fit(X, y)
    
    def predict(self, X):
        return self.model.predict(X)
    
    def score(self, X, y):
        return self.model.score(X, y)
    
if __name__ == "__main__":
    net = EEGNet().cuda(0)
    dummy = torch.randn(3, 1, 10, 256).cuda(0)
    print(net(dummy))
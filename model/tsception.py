import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, pool_size):
        super(ConvBlock, self).__init__()
        # 手动计算 same padding for time dimension (W)
        pad_h = 0
        pad_w = kernel_size[1] // 2  # 保证 'same' padding in time
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=(pad_h, pad_w), bias=False)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        # self.silu = nn.SiLU()
        self.avg_pool = nn.AvgPool2d(kernel_size=(1, pool_size), stride=(1, pool_size))

    def forward(self, x):
        x = self.conv(x)
        x = self.leaky_relu(x)
        # x = self.silu(x)
        x = self.avg_pool(x)
        return x


class TSception(nn.Module):
    def conv_block(self, in_chan, out_chan, kernel, step, pool):
        return nn.Sequential(
            nn.Conv2d(in_channels=in_chan, out_channels=out_chan,
                      kernel_size=kernel, stride=step),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(1, pool), stride=(1, pool)))

    def __init__(self, num_classes, input_size, sampling_rate, num_T, num_S, hidden, dropout_rate):
        # input_size: 1 x EEG channel x datapoint
        super(TSception, self).__init__()
        self.inception_window = [0.5, 0.25, 0.125]
        self.pool = 8
        # by setting the convolutional kernel being (1,lenght) and the strids being 1 we can use conv2d to
        # achieve the 1d convolution operation
        self.Tception1 = self.conv_block(1, num_T, (1, int(self.inception_window[0] * sampling_rate)), 1, self.pool)
        self.Tception2 = self.conv_block(1, num_T, (1, int(self.inception_window[1] * sampling_rate)), 1, self.pool)
        self.Tception3 = self.conv_block(1, num_T, (1, int(self.inception_window[2] * sampling_rate)), 1, self.pool)

        self.Sception1 = self.conv_block(num_T, num_S, (int(input_size[1]), 1), 1, int(self.pool*0.25))
        self.Sception2 = self.conv_block(num_T, num_S, (int(input_size[1] * 0.5), 1), (int(input_size[1] * 0.5), 1),
                                         int(self.pool*0.25))
        self.fusion_layer = self.conv_block(num_S, num_S, (3, 1), 1, 4)
        self.BN_t = nn.BatchNorm2d(num_T)
        self.BN_s = nn.BatchNorm2d(num_S)
        self.BN_fusion = nn.BatchNorm2d(num_S)

        self.fc = nn.Sequential(
            nn.Linear(num_S, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        y = self.Tception1(x)
        out = y
        y = self.Tception2(x)
        out = torch.cat((out, y), dim=-1)
        y = self.Tception3(x)
        out = torch.cat((out, y), dim=-1)
        out = self.BN_t(out)
        z = self.Sception1(out)
        out_ = z
        z = self.Sception2(out)
        out_ = torch.cat((out_, z), dim=2)
        out = self.BN_s(out_)
        out = self.fusion_layer(out)
        out = self.BN_fusion(out)
        out = torch.squeeze(torch.mean(out, dim=-1), dim=-1)
        out = self.fc(out)
        return out

class TSceptionIJCNN(nn.Module):
    def __init__(self, num_classes, Chans, sampling_rate, num_T, num_S, hidden, dropout_rate, pool=8):
        super(TSceptionIJCNN, self).__init__()
        self.num_T = num_T
        self.num_S = num_S

        # Inception kernel sizes (time domain)
        inception_window = [0.5, 0.25, 0.125]
        kernel_sizes = [int(sampling_rate * w) for w in inception_window]

        # --- Time-domain Branches ---
        self.t_conv1 = ConvBlock(1, num_T, (1, kernel_sizes[0]), 1, pool)
        self.t_conv2 = ConvBlock(1, num_T, (1, kernel_sizes[1]), 1, pool)
        self.t_conv3 = ConvBlock(1, num_T, (1, kernel_sizes[2]), 1, pool)

        # BatchNorm after time concat: channels = num_T, height = Chans, width = T_out
        self.t_bn = nn.BatchNorm2d(num_T * 3)  # 3 branches

        self.s_conv1 = ConvBlock(num_T * 3, num_S, (Chans, 1), (Chans, 1), int(pool * 0.25))

        s_kernel = 11
        s_stride = 11
        self.s_conv2 = ConvBlock(num_T * 3, num_S, (s_kernel, 1), (s_stride, 1), int(pool * 0.25))

        # Now both s_conv1 and s_conv2 output H=1
        self.s_bn = nn.BatchNorm2d(num_S * 2)

        del self.s_conv1, self.s_conv2

        # Rebuild with original kernels, then align via pooling
        self.s_conv1 = ConvBlock(num_T * 3, num_S, (Chans, 1), (Chans, 1), int(pool * 0.25))     # H_out = 1
        self.s_conv2 = ConvBlock(num_T * 3, num_S, (int(Chans*0.5), 1), (int(Chans*0.5), 1), int(pool * 0.25))  # H_out = 2 for Chans=21

        # Add adaptive pooling to align height
        self.align_pool = nn.AdaptiveAvgPool2d((1, None))  # Target H=1, keep W
        self.s_bn = nn.BatchNorm2d(num_S)

        self.fusion_conv = ConvBlock(num_S, num_S, (2, 1), (2, 1), 4)  # pool=4 in time
        self.fusion_bn = nn.BatchNorm2d(num_S)

        self.fc1 = nn.Linear(16, hidden, bias=False) # 手动计算
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden, num_classes, bias=False)

    def forward(self, x):
        # Input: (B, Chans, Samples)
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (B, 1, Chans, Samples)

        # --- Time-domain ---
        x1 = self.t_conv1(x)  
        x2 = self.t_conv2(x)  
        x3 = self.t_conv3(x)  

        # Concat along time (W) axis
        x = torch.cat([x1, x2, x3], dim=1) 
        x = self.t_bn(x)

        # --- Spatial-domain ---
        y1 = self.s_conv1(x)  
        y2 = self.s_conv2(x)  

        # Align y2 to H=1
        y2 = self.align_pool(y2)  # (B, num_S, 1, T_s)

        # Concat along Chans (H) axis
        y = torch.cat([y1, y2], dim=2)  # (B, num_S, 2, T_s)
        y = self.s_bn(y)

        # --- Fusion ---
        z = self.fusion_conv(y)  # (B, num_S, 1, T_f)
        z = self.fusion_bn(z)

        # --- Global Pooling ---
        # Pool over time
        z = F.adaptive_avg_pool2d(z, (1, 1))  # (B, num_S, 1, 1)
        z = z.view(z.size(0), -1)  # (B, num_S)

        # --- Classifier ---
        z = F.relu(self.fc1(z))
        z = self.dropout(z)
        z = self.fc2(z)  # logits
        return z


if __name__ == "__main__":
    model = TSceptionIJCNN(num_classes=3, Chans=10, sampling_rate=250, num_T=32, num_S=16,
                          hidden=16, dropout_rate=0.5, pool=4)
    data = torch.randn((2, 1, 10, 1250))
    out = model(data)
    print(out.shape)
    print(f"output: {out}")
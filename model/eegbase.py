import torch
import torch.nn as nn
import torch.nn.functional as F

class EEGNet(nn.Module):
    def __init__(self, nb_classes, Chans=21, Samples=2500, dropoutRate=0.5, 
                 kernLength=512, F1=8, D=2, F2=16, norm_rate=0.25):
        super(EEGNet, self).__init__()

        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.Chans = Chans
        self.norm_rate = norm_rate

        # Block 1: Temporal Conv + Depthwise Conv
        # Temporal Conv: (1, kernLength)
        self.temporal_conv = nn.Conv2d(1, F1, (1, kernLength), padding='same', bias=False)
        self.batch_norm1 = nn.BatchNorm2d(F1)

        # Depthwise Conv: (Chans, 1)
        self.depthwise_conv = nn.Conv2d(F1, F1 * D, (Chans, 1), groups=F1, bias=False)
        self.batch_norm2 = nn.BatchNorm2d(F1 * D)
        self.elu = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 20))
        self.dropout1 = nn.Dropout(dropoutRate)

        # Block 2: Separable Conv (Depthwise + Pointwise)
        # Depthwise: (1, 128)
        self.sep_depth_conv = nn.Conv2d(F1 * D, F1 * D, (1, 128), padding='same', 
                                        groups=F1 * D, bias=False)
        self.sep_point_conv = nn.Conv2d(F1 * D, F2, (1, 1), bias=False)
        self.batch_norm3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 40))
        self.dropout2 = nn.Dropout(dropoutRate)

        # Fully Connected Layer (Dense with max_norm constraint)
        # We need to compute the flattened size after pooling
        # Let's compute it dynamically in forward or assume fixed input
        # For Samples=2500, after pool1 (//20) and pool2 (//40) -> 2500 // 20 // 40 = 3.125 -> but due to padding, it's preserved
        # Actually: 'same' padding -> spatial size preserved before pooling
        # So after pool1: T // 20, after pool2: T // 20 // 40 = T // 800
        # For Samples=2500 -> 2500 // 800 = 3.125 -> but pooling is floor, so let's compute exactly

        # Instead, we can compute flattened size dynamically
        self.flatten_size = self._get_flatten_size(Chans, Samples)

        # Final dense layer with weight normalization (approximating max_norm)
        self.dense = nn.Linear(self.flatten_size, nb_classes)
        # Apply max_norm constraint manually during training or use weight_norm
        # Here we just use standard linear; max_norm can be enforced in training loop

    def _get_flatten_size(self, Chans, Samples):
        """Helper function to compute output size after conv/pool layers"""
        x = torch.zeros(1, 1, Chans, Samples)
        with torch.no_grad():
            x = self.temporal_conv(x)
            x = self.batch_norm1(x)
            x = self.depthwise_conv(x)
            x = self.batch_norm2(x)
            x = self.elu(x)
            x = self.pool1(x)
            x = self.dropout1(x)
            x = self.sep_depth_conv(x)
            x = self.sep_point_conv(x)
            x = self.batch_norm3(x)
            x = self.elu(x)
            x = self.pool2(x)
            x = self.dropout2(x)
        return x.view(1, -1).size(1)

    def forward(self, x):
        # x shape: (batch, 1, Chans, Samples) -> like (B, C, H, W)
        if x.dim() == 3:
            x = x.unsqueeze(1)  # Add channel: (B, Chans, Samples) -> (B, 1, Chans, Samples)

        # Block 1
        x = self.temporal_conv(x)           # (B, F1, Chans, Samples)
        x = self.batch_norm1(x)
        x = self.depthwise_conv(x)          # (B, F1*D, 1, Samples)
        x = self.batch_norm2(x)
        x = self.elu(x)
        x = self.pool1(x)                   # (B, F1*D, 1, Samples//20)
        x = self.dropout1(x)

        # Block 2: Separable Conv
        x = self.sep_depth_conv(x)          # Depthwise: (B, F1*D, 1, Samples//20)
        x = self.sep_point_conv(x)          # Pointwise: (B, F2, 1, Samples//20)
        x = self.batch_norm3(x)
        x = self.elu(x)
        x = self.pool2(x)                   # (B, F2, 1, Samples//800)
        x = self.dropout2(x)

        # Flatten
        x = x.contiguous().view(x.size(0), -1)  # Flatten

        # Dense + Softmax
        x = self.dense(x)
        x = F.softmax(x, dim=1)

        return x
    
    
if __name__ == "__main__":
    model = EEGNet(nb_classes=3, Chans=10, Samples=1250)
    print(model)
    input_data = torch.randn(5, 1, 10, 1250)  # Batch of 5 samples
    output = model(input_data)
    print(output.shape)  # Should be (5, 2)
    print(f"output: {output}")
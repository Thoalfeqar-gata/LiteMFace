import torch
import torch.nn as nn
import torch.nn.functional as F
from multitask.LiteMFace.attention_modules import CBAM, ECANet, CoordinateAttention

##########

# Depthwise Separable Convolution

##########
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()
        
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size, 
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, 
            stride=1, padding=0, bias=False
        )
        self.bn_depthwise = nn.BatchNorm2d(in_channels)
        self.bn_pointwise = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)



    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn_depthwise(x)
        x = self.relu(x)
        
        x = self.pointwise(x)
        x = self.bn_pointwise(x)
        return x


class ScalarWeightedFusion(nn.Module):
    def __init__(self, out_channel_dim=512, stage_dims=[96, 192, 384, 768]):
        super(ScalarWeightedFusion, self).__init__()
        
        self.activation = nn.ReLU(inplace=True)
        
        
        # Stage 0: 56x56 -> 7x7 (Requires 3 spatial downsamples)
        self.stage_0_project = nn.Sequential(
            DepthwiseSeparableConv(stage_dims[0], stage_dims[0], kernel_size = 3, stride=2, padding=1),
            self.activation,
            DepthwiseSeparableConv(stage_dims[0], out_channel_dim, kernel_size = 7, stride=4, padding=3),
            self.activation,
        )
        
        # Stage 1: 28x28 -> 7x7 (Requires 2 spatial downsamples)
        self.stage_1_project = nn.Sequential(
            DepthwiseSeparableConv(stage_dims[1], out_channel_dim, kernel_size = 7, stride=4, padding = 3),
            self.activation
        )
        
        # Stage 2: 14x14 -> 7x7 (Requires 1 spatial downsample)
        self.stage_2_project = nn.Sequential(
            DepthwiseSeparableConv(stage_dims[2], out_channel_dim, kernel_size = 3, stride=2, padding = 1),
            self.activation
        )
        
        # Stage 3: 7x7 -> 7x7 (No spatial downsample, just 1x1 channel projection)
        self.stage_3_project = nn.Sequential(
            nn.Conv2d(stage_dims[3], out_channel_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channel_dim),
            self.activation
        )

        # 4 scalar values, initialized to 1.0
        self.stage_weights = nn.Parameter(torch.ones(4, dtype=torch.float32))
        self.epsilon = 1e-4 # Prevents division by zero

    def forward(self, multiscale_features):
        stage_0, stage_1, stage_2, stage_3 = multiscale_features
        
        # Project everything to (Batch, out_channel_dim, 7, 7)
        p0 = self.stage_0_project(stage_0)
        p1 = self.stage_1_project(stage_1)
        p2 = self.stage_2_project(stage_2)
        p3 = self.stage_3_project(stage_3)
        
        # Calculate normalized scalar weights
        w_normalized = F.softmax(self.stage_weights, dim=0)
        
        # Additive Fusion multiplied by the learned scalars
        fused_features = (w_normalized[0] * p0) + \
                         (w_normalized[1] * p1) + \
                         (w_normalized[2] * p2) + \
                         (w_normalized[3] * p3)

        return fused_features
    

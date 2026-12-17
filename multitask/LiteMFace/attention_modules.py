import torch 
import torch.nn as nn
import torch.nn.functional as F
import math


##########

# Coordinate attention (Spatial Attention): https://github.com/houqb/CoordAttention/blob/main/coordatt.py

##########

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6

class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)

class CoordinateAttention(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordinateAttention, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()
        
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        

    def forward(self, x):
        identity = x
        
        n,c,h,w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y) 
        
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h

        return out
    

########

# ECANet (Channel Attention): https://github.com/BangguWu/ECANet/blob/master/models/eca_module.py

########

class ECANet(nn.Module):
    """Constructs a ECA module.

    Args:
        channel: Number of channels of the input feature map
        k_size: Adaptive selection of kernel size
    """
    def __init__(self, channel_dim, gamma = 2, b = 1):
        super(ECANet, self).__init__()
        t = int(abs((math.log(channel_dim, 2) + b) / gamma))
        k_size = t if t % 2 else t + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False) 
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)

##########

# CBAM (Channel and Spatial Attention)

##########
class SAM(nn.Module):
    def __init__(self, bias=False):
        super(SAM, self).__init__()
        self.bias = bias

        self.conv = nn.Conv2d(in_channels=2, out_channels=1, 
                              kernel_size=7, stride=1, padding=3, 
                              dilation=1, bias=self.bias)

    def forward(self, x):
        max_pool = torch.max(x, 1)[0].unsqueeze(1)
        avg_pool = torch.mean(x, 1).unsqueeze(1)
        
        concat = torch.cat((max_pool, avg_pool), dim=1)
        
        mask = self.conv(concat)
        mask = torch.sigmoid(mask)
        
        return x * mask 

class CAM(nn.Module):
    def __init__(self, channels, reduction):
        super(CAM, self).__init__()
        
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=True), # nn.Conv2d(kernel_size = 1) is equivalent to a nn.Linear, but cleaner to implement
            nn.SiLU(inplace=True), # SiLU Is smoother than ReLU
            nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False)
        )

    def forward(self, x):
        # Global Pooling
        max_pool = F.adaptive_max_pool2d(x, output_size=1)
        avg_pool = F.adaptive_avg_pool2d(x, output_size=1)
        
        linear_max = self.mlp(max_pool)
        linear_avg = self.mlp(avg_pool)
        
        mask = linear_max + linear_avg
        mask = torch.sigmoid(mask)
        
        return x * mask
    
class CBAM(nn.Module):
    def __init__(self, channels, reduction=8, skip_connection = True):
        super(CBAM, self).__init__()
        self.cam = CAM(channels=channels, reduction=reduction)
        self.sam = SAM(bias=False)
        self.skip_connection = skip_connection

    def forward(self, x):
        residual = x
        x = self.cam(x)
        x = self.sam(x)

        if self.skip_connection:
            return residual + x
        else:
            return x
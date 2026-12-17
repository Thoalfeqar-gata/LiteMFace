import torch
import torch.nn as nn
from multitask.LiteMFace.attention_modules import CBAM


##########################

#      Subnets

##########################

class BasicHead(nn.Module):
    """
        This module defines the basic head for each subnet. 
        The subnet's job will be to only turn the features extracted by this module into
        usable logits for prediction.
    """
    def __init__(self, fusion_out_channel_dim = 512, dim = 256, dropout_rate = 0.2):
        super(BasicHead, self).__init__()
        
        self.head = nn.Sequential(
            CBAM(fusion_out_channel_dim, reduction = 16),
            nn.AdaptiveAvgPool2d(output_size = (1,1)),
            nn.Flatten(),
            
            nn.Linear(in_features = fusion_out_channel_dim, out_features = dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace = True),
            nn.Dropout(dropout_rate),

            nn.Linear(in_features = dim, out_features = dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace = True),
            nn.Dropout(dropout_rate),
        )
    
    def forward(self, fused_features):
        return self.head(fused_features)


class AgeEstimationSubnet(nn.Module):
    def __init__(self, min_age = 0, max_age = 101, fusion_out_channel_dim = 512, dim = 128):
        super(AgeEstimationSubnet, self).__init__()
        self.num_classes = max_age - min_age + 1

        self.basic_head = BasicHead(fusion_out_channel_dim=fusion_out_channel_dim, dim = dim)

        self.head = nn.Sequential(
            self.basic_head,
            nn.Linear(in_features = dim, out_features = self.num_classes, bias = True),
        )

    def forward(self, multiscale_features):
        return self.head(multiscale_features)


class GenderRecognitionSubnet(nn.Module):
    def __init__(self, fusion_out_channel_dim = 512, dim = 128):
        super(GenderRecognitionSubnet, self).__init__()
        
        self.basic_head = BasicHead(fusion_out_channel_dim=fusion_out_channel_dim, dim = dim)

        self.head = nn.Sequential( # A simple binary classification head
            self.basic_head,
            nn.Linear(in_features = dim, out_features = 1, bias = True),
        )
    
    def forward(self, multiscale_features):
        return self.head(multiscale_features)


class EmotionRecognitionSubnet(nn.Module):
    def __init__(self, fusion_out_channel_dim = 512, num_classes = 7, dim = 512):
        super(EmotionRecognitionSubnet, self).__init__()

        self.basic_head = BasicHead(fusion_out_channel_dim = fusion_out_channel_dim, dim = dim, dropout_rate = 0.4)

        self.head = nn.Sequential(
            self.basic_head,
            nn.Linear(in_features = dim, out_features = num_classes, bias = True),
        )

    def forward(self, multiscale_features):
        return self.head(multiscale_features)


class RaceRecognitionSubnet(nn.Module):
    def __init__(self, num_classes = 5, fusion_out_channel_dim = 512, dim = 256):
        super(RaceRecognitionSubnet, self).__init__()

        self.basic_head = BasicHead(fusion_out_channel_dim=fusion_out_channel_dim, dim = dim)

        self.head = nn.Sequential(
            self.basic_head,
            nn.Linear(in_features = dim, out_features = num_classes, bias = True),
        )
    
    def forward(self, multiscale_features):
        return self.head(multiscale_features)


class GroupedAttributeHead(nn.Module):
    def __init__(self, num_classes, in_channels=512, bottleneck_dim=128, dropout_rate=0.4):
        super().__init__()
        
        self.compress = nn.Sequential(
            nn.Conv2d(in_channels, bottleneck_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_dim),
            nn.ReLU(inplace=True)
        )
        
        self.cbam = CBAM(channels=bottleneck_dim)
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        self.classifier = nn.Sequential(
            nn.Linear(bottleneck_dim, bottleneck_dim),
            nn.BatchNorm1d(bottleneck_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(bottleneck_dim, num_classes)
        )

    def forward(self, x):
        # Input: (Batch, in_channels, 7, 7)
        x = self.compress(x)  
        x = self.cbam(x)      
        x = self.gap(x)       
        x = torch.flatten(x, 1)
        return self.classifier(x)

class AttributeRecognitionSubnet(nn.Module):
    def __init__(self, fusion_out_channel_dim = 512, bottleneck_dim=128):
        super(AttributeRecognitionSubnet, self).__init__()

        # Define Groups
        self.attribute_groups = {
            'Whole' : ['Attractive', 'Blurry', 'Chubby', 'Heavy_Makeup', 'Oval_Face', 'Pale_Skin', 'Male', 'Young'],
            'Hair' : ['Bald', 'Bangs', 'Black_Hair', 'Blond_Hair', 'Brown_Hair', 'Gray_Hair', 'Receding_Hairline', 'Straight_Hair', 'Wavy_Hair', 'Wearing_Hat'],
            'Eyes' : ['Arched_Eyebrows', 'Bags_Under_Eyes', 'Bushy_Eyebrows', 'Eyeglasses', 'Narrow_Eyes'],
            'Nose' : ['Big_Nose', 'Pointy_Nose'],
            'Cheek' : ['High_Cheekbones', 'Rosy_Cheeks', 'Wearing_Earrings', 'Sideburns'],
            'Mouth' : ['5_o_Clock_Shadow', 'Big_Lips', 'Mouth_Slightly_Open', 'Mustache', 'Wearing_Lipstick', 'No_Beard', 'Smiling', 'Goatee'],
            'Neck' : ['Wearing_Necklace', 'Wearing_Necktie', 'Double_Chin']
        }
        
        self.heads = nn.ModuleList()
        
        # Instantiate 7 lightweight, pre-bottlenecked heads
        for group_name, attributes in self.attribute_groups.items():
            num_classes = len(attributes)
            self.heads.append(
                GroupedAttributeHead(
                    in_channels=fusion_out_channel_dim, 
                    bottleneck_dim=bottleneck_dim, 
                    num_classes=num_classes
                )
            )

    def forward(self, multiscale_features):
        outputs = []
        
        for head in self.heads:
            logits = head(multiscale_features) 
            outputs.append(logits)
        
        return torch.cat(outputs, dim=1)


class HeadPoseEstimationSubnet(nn.Module):
    def __init__(self, fusion_out_channel_dim = 512, dim = 256):
        super(HeadPoseEstimationSubnet, self).__init__()
        self.basic_head = BasicHead(fusion_out_channel_dim=fusion_out_channel_dim, dim=dim, dropout_rate = 0.4)
        self.head = nn.Sequential(
            self.basic_head,
            nn.Linear(in_features=dim, out_features=6, bias=True)
        )  
    
    def forward(self, multiscale_features):
        return self.head(multiscale_features)
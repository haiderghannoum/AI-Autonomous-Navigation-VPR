import torch
import torch.nn as nn
import torch.nn.functional as F
# Import ResNet101 
from torchvision import models
from torchvision.models import resnet101, ResNet101_Weights

class ConvAP(nn.Module):
    def __init__(self, in_channels, out_channels=1024):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.conv(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return F.normalize(x, p=2, dim=1)

class VPRModel(nn.Module):
    def __init__(self, backbone_arch="resnet101", descriptor_dim=1024):
        super().__init__()
        
        # Load ResNet101 pretrained weights
        base_model = resnet101(weights=ResNet101_Weights.DEFAULT)
        
        #  Apply the GSV-Cities stride trick to the ResNet101 Layer 4
        base_model.layer4[0].conv2.stride = (1, 1)
        base_model.layer4[0].downsample[0].stride = (1, 1)
        
        # Keep the feature extraction layers
        self.backbone = nn.Sequential(
            base_model.conv1,
            base_model.bn1,
            base_model.relu,
            base_model.maxpool,
            base_model.layer1,
            base_model.layer2,
            base_model.layer3,
            base_model.layer4
        )
        
        #  ResNet101 Layer 4 still outputs 2048 channels,
        # so our ConvAP aggregator configuration remains perfectly compatible.
        self.aggregator = ConvAP(in_channels=2048, out_channels=descriptor_dim)

    def forward(self, x):
        features = self.backbone(x)
        global_descriptor = self.aggregator(features)
        return global_descriptor




class VPRFeatureExtractor(nn.Module):

    def __init__(self, embedding_dim=128):
        super(VPRFeatureExtractor, self).__init__()
        # Load backbone
        resnet = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)

        # Remove default linear classification layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Add custom projection head for feature embeddings
        self.fc = nn.Linear(resnet.fc.in_features, embedding_dim)

    def forward(self, x):
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        # L2-normalize feature vector so cosine similarity = Euclidean distance
        return F.normalize(x, p=2, dim=1)
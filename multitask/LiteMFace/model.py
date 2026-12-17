import torch
import torch.nn as nn
import torch.nn.functional as F
from multitask.LiteMFace.attention_modules import CBAM
from backbones import backbones
from utility_scripts import face_recognition_heads
from multitask.LiteMFace.subnets import  EmotionRecognitionSubnet, AgeEstimationSubnet, GenderRecognitionSubnet, RaceRecognitionSubnet, AttributeRecognitionSubnet, HeadPoseEstimationSubnet
from multitask.face_recognition_subnet import FaceRecognitionEmbeddingSubnet
from multitask.LiteMFace.multiscale_fusion import  HierarchicalMultiScaleFusion, CascadingMultiScaleFusion, NoFusion, ScalarWeightedFusion
from utility_scripts.pose_estimation_utilities import compute_rotation_matrix_from_ortho6d

class LiteMFace(nn.Module):
    def __init__(self, num_classes, **kwargs):
        """
            Args:
            kwargs: contains all the hyperparameters.
        """
        super().__init__()

        ##########################
        # Hyperparameters
        # Backbone args
        self.backbone_name = kwargs.get('backbone_name')
        self.pretrained_backbone_path = kwargs.get('pretrained_backbone_path')
        self.pretrained_face_recognition_path = kwargs.get('pretrained_face_recognition_subnet_path')
        self.pretrained_margin_head_path = kwargs.get('pretrained_margin_head_path')
        self.imagenet_pretrained = kwargs.get('pretrained')
        self.pretrained_compiled = kwargs.get('pretrained_compiled')

        # Face recognition args
        self.head_type = kwargs.get('head_type')
        self.embedding_dim = kwargs.get('embedding_dim')
        self.num_classes = num_classes
        self.margin = kwargs.get('margin')
        self.scale = kwargs.get('scale')
        self.h = kwargs.get('h')
        self.t_alpha = kwargs.get('t_alpha')

        # Subnet args
        self.multiscale_fusion_type = kwargs.get('multiscale_fusion_type')
        self.channel_downsample_ratios = kwargs.get('channel_downsample_ratios')
        self.subnet_embedding_dim = kwargs.get('subnet_embedding_dim')
        self.fusion_out_channel_dim = kwargs.get('fusion_out_channel_dim')
        ############################
        
        
        ##########
        # Backbone
        ##########

        # Encoder + face recognition subnet
        self.backbone = backbones.get_backbone(self.backbone_name)
        self.multiscale_feature_dim = self.backbone.get_multiscale_feature_dim()
        self.multiscale_feature_dim = [dim[1] for dim in self.multiscale_feature_dim]  # Extract channel dimensions only
        print(f'Multiscale feature dimensions from backbone: {self.multiscale_feature_dim}')
        self.face_recognition_embedding_subnet = FaceRecognitionEmbeddingSubnet(feature_embedding_dim=self.multiscale_feature_dim[-1], embedding_dim=self.embedding_dim)
        self.margin_head = face_recognition_heads.build_head(
            head_type=self.head_type,
            embedding_size=self.embedding_dim,
            classnum=self.num_classes,
            m=self.margin,
            h=self.h,
            s=self.scale,
            t_alpha=self.t_alpha
        )

        # Load backbone weights, face recognition subnet weights, and margin head weights if specified
        # Assuming the backbone was pretrained in a compiled model setting, remove the '_orig_mod.' prefix from the state dict keys when loading into a non-compiled model
        if self.pretrained_backbone_path is not None:
            state_dict = torch.load(self.pretrained_backbone_path, map_location='cpu')
            # Always strip '_orig_mod.' prefix if loading into a non-compiled backbone
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
            self.backbone.load_state_dict(state_dict)
            print(f'Loaded pretrained backbone from {self.pretrained_backbone_path}.')

        if self.pretrained_face_recognition_path:
            state_dict = torch.load(self.pretrained_face_recognition_path, map_location='cpu')
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
            self.face_recognition_embedding_subnet.load_state_dict(state_dict)
            print(f'Loaded pretrained face recognition subnet from {self.pretrained_face_recognition_path}')

        if self.pretrained_margin_head_path:
            state_dict = torch.load(self.pretrained_margin_head_path, map_location='cpu')
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
            self.margin_head.load_state_dict(state_dict)
            print(f'Loaded pretrained margin head from {self.pretrained_margin_head_path}\n')


        ##########
        # Subnets
        ##########

        if self.multiscale_fusion_type == 'hierarchical':
            self.feature_fusion = HierarchicalMultiScaleFusion(stage_dims = self.multiscale_feature_dim, out_channel_dim = self.fusion_out_channel_dim)
        elif self.multiscale_fusion_type == 'cascading':
            self.feature_fusion = CascadingMultiScaleFusion(stage_dims = self.multiscale_feature_dim, out_channel_dim = self.fusion_out_channel_dim)
        elif self.multiscale_fusion_type == 'scalar_weighted':
            self.feature_fusion = ScalarWeightedFusion(stage_dims = self.multiscale_feature_dim, out_channel_dim = self.fusion_out_channel_dim)
        elif self.multiscale_fusion_type == 'no_fusion':
            self.feature_fusion = NoFusion(stage_dims = self.multiscale_feature_dim, out_channel_dim = self.fusion_out_channel_dim)
        else:
            raise ValueError(f'Unknown multiscale fusion type: {self.multiscale_fusion_type}')


        # Emotion Recognition
        self.emotion_recognition_subnet = EmotionRecognitionSubnet(
            fusion_out_channel_dim=self.fusion_out_channel_dim, 
        )

        # Age Estimation
        self.age_estimation_subnet = AgeEstimationSubnet(
            fusion_out_channel_dim=self.fusion_out_channel_dim, 
        )

        # Gender Recognition
        self.gender_recognition_subnet = GenderRecognitionSubnet(
            fusion_out_channel_dim=self.fusion_out_channel_dim, 
        )

        # Race Recognition
        self.race_recognition_subnet = RaceRecognitionSubnet(
            fusion_out_channel_dim=self.fusion_out_channel_dim, 
        )

        # Attribute Recognition
        self.attribute_recognition_subnet = AttributeRecognitionSubnet(
            fusion_out_channel_dim=self.fusion_out_channel_dim, 
        )

        # Head pose estimation
        self.head_pose_estimation_subnet = HeadPoseEstimationSubnet(
            fusion_out_channel_dim=self.fusion_out_channel_dim, 
        )
 

    def forward(self, x):
        
        multiscale_features = self.backbone(x)
        
        # Face recognition
        normalized_embedding, embedding_norm = self.face_recognition_embedding_subnet(multiscale_features)
        
        # Multiscale fusion
        fused_features = self.feature_fusion(multiscale_features)

        # Emotion Recognition
        emotion_output = self.emotion_recognition_subnet(fused_features)
        
        # Age Estimation
        age_output = self.age_estimation_subnet(fused_features)
        
        # Gender Recognition
        gender_output = self.gender_recognition_subnet(fused_features)

        # Race Recognition
        race_output = self.race_recognition_subnet(fused_features)

        # Attribute Recognition
        attribute_output = self.attribute_recognition_subnet(fused_features)

        # Head Pose 
        head_pose_output = self.head_pose_estimation_subnet(fused_features)
        return (normalized_embedding, embedding_norm), emotion_output, age_output, gender_output, race_output, attribute_output, head_pose_output

    def get_face_recognition_logits(self, normalized_embedding, embedding_norm, labels):
        return self.margin_head(normalized_embedding, embedding_norm, labels)
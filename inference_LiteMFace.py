import torch, torch.nn as nn, os, cv2, numpy as np
import torch.nn.functional as F
import argparse
from backbones import backbones
from multitask.LiteMFace.subnets import  EmotionRecognitionSubnet, AgeEstimationSubnet, GenderRecognitionSubnet, RaceRecognitionSubnet, AttributeRecognitionSubnet, HeadPoseEstimationSubnet
from multitask.face_recognition_subnet import FaceRecognitionEmbeddingSubnet
from configs.LiteMFace.train_mobilevit_v3_b_face_age_gender_race_emotion_attribute_pose_LiteMFace_scalar_fusion import config
from utility_scripts.age_estimation_utilities import get_age_expectation
from fvcore.nn import FlopCountAnalysis, parameter_count
from utility_scripts.pose_estimation_utilities import compute_rotation_matrix_from_ortho6d, matrix_to_euler_angles
from multitask.LiteMFace.multiscale_fusion import ScalarWeightedFusion

class LiteMFace(nn.Module):
    def __init__(self, skip_compilation = False, **kwargs):
        """
            Args:
            kwargs: contains all the hyperparameters.
        """
        super().__init__()

        self.skip_compilation = skip_compilation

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
        self.margin = kwargs.get('margin')
        self.scale = kwargs.get('scale')
        self.h = kwargs.get('h')
        self.t_alpha = kwargs.get('t_alpha')

        # Subnet args
        self.multiscale_fusion_type = kwargs.get('multiscale_fusion_type')
        self.channel_downsample_ratios = kwargs.get('channel_downsample_ratios')
        self.compile_backbone = kwargs.get('compile_backbone', False)
        self.compile_subnets = kwargs.get('compile_subnets', False)
        self.subnet_embedding_dim = kwargs.get('subnet_embedding_dim')
        self.fusion_out_channel_dim = kwargs.get('fusion_out_channel_dim')
        
        
        ##########
        # Backbone
        ##########

        # Obtain the backbone
        self.backbone = backbones.get_backbone(
            backbone_name = self.backbone_name, 
        )

        # Load backbone weights if specified
        if self.pretrained_backbone_path is not None:
            state_dict = torch.load(self.pretrained_backbone_path, map_location='cpu')
            # Always strip '_orig_mod.' prefix if loading into a non-compiled backbone
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
            self.backbone.load_state_dict(state_dict)
            print(f'Loaded pretrained backbone from {self.pretrained_backbone_path}.')

        # Compile the backbone if requested and not skipping
        if self.compile_backbone and not self.skip_compilation:
            self.backbone = torch.compile(self.backbone)
            print('Compiled the backbone.')
        

        ##########
        # Subnets
        ##########
        self.multiscale_feature_dims = self.backbone.get_multiscale_feature_dim()
        self.multiscale_feature_dims = [feature_dim[1] for feature_dim in self.multiscale_feature_dims] # get the channel dimensions of the multiscale features
        
        # Face Recognition
        self.face_recognition_embedding_subnet = FaceRecognitionEmbeddingSubnet(
            feature_embedding_dim=self.multiscale_feature_dims[-1],
            embedding_dim=self.embedding_dim
        )

        if self.pretrained_face_recognition_path:
            state_dict = torch.load(self.pretrained_face_recognition_path, map_location='cpu')
            state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
            self.face_recognition_embedding_subnet.load_state_dict(state_dict)
            print(f'Loaded pretrained face recognition subnet from {self.pretrained_face_recognition_path}')

        if self.multiscale_fusion_type == 'hierarchical':
            self.feature_fusion = HierarchicalMultiScaleFusion(stage_dims = self.multiscale_feature_dims, out_channel_dim = self.fusion_out_channel_dim)
        elif self.multiscale_fusion_type == 'cascading':
            self.feature_fusion = CascadingMultiScaleFusion(stage_dims = self.multiscale_feature_dims, out_channel_dim = self.fusion_out_channel_dim)
        elif self.multiscale_fusion_type == 'scalar_weighted':
            self.feature_fusion = ScalarWeightedFusion(stage_dims = self.multiscale_feature_dims, out_channel_dim = self.fusion_out_channel_dim)
        elif self.multiscale_fusion_type == 'no_fusion':
            self.feature_fusion = NoFusion(stage_dims = self.multiscale_feature_dims, out_channel_dim = self.fusion_out_channel_dim)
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


        if self.compile_subnets and not self.skip_compilation:
            self.face_recognition_embedding_subnet = torch.compile(self.face_recognition_embedding_subnet)
            self.margin_head = torch.compile(self.margin_head)
            self.emotion_recognition_subnet = torch.compile(self.emotion_recognition_subnet)
            self.age_estimation_subnet = torch.compile(self.age_estimation_subnet)
            self.gender_recognition_subnet = torch.compile(self.gender_recognition_subnet)
            self.race_recognition_subnet = torch.compile(self.race_recognition_subnet)
            self.attribute_recognition_subnet = torch.compile(self.attribute_recognition_subnet)
            self.head_pose_estimation_subnet = torch.compile(self.head_pose_estimation_subnet)
            self.feature_fusion = torch.compile(self.feature_fusion)
            print('Compiled the model subnets.')

 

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

def get_model(config, weights_path):
    model = LiteMFace(**config)
    model.load_state_dict(
        torch.load(weights_path)
    )
    model.eval()

    return model


def inference(model, img):
    image = cv2.imread(img)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (112, 112))
    image = image.transpose((2, 0, 1))
    image = torch.from_numpy(image).float()
    image = image.unsqueeze(0).float()
    image = image / 255.0
    image = (image - 0.5) / 0.5

    (normalized_embedding, embedding_norm), emotion_output, age_output, gender_output, race_output, attribute_output, head_pose_output = model(image)

    return normalized_embedding, emotion_output, age_output, gender_output, race_output, attribute_output, head_pose_output


def get_age_expectation(logits, min_age = 0, max_age = 101):
    log_probs = F.log_softmax(logits, dim=1) 
    probs = torch.exp(log_probs)
    ages = torch.arange(min_age, max_age + 1, device=logits.device).float()
    expectation = torch.sum(probs * ages, dim=1)

    return expectation.squeeze(0).detach().cpu().numpy()


def print_predictions(model, img):
    normalized_embedding, emotion_output, age_output, gender_output, race_output, attribute_output, head_pose_output = inference(model, img)

    # emotion_recognition
    emotion_label_translation = {
    0 : 'neutral',
    1 : 'happiness',
    2 : 'sadness',
    3 : 'surprise',
    4 : 'fear',
    5 : 'disgust',
    6 : 'anger'
    }

    print(f'Emotion: {emotion_label_translation[torch.argmax(emotion_output, dim=1).item()]}')

    # age estimation
    print(f'Age: {get_age_expectation(age_output)}')

    # gender recognition
    print(f'Gender: {"Male" if int(torch.sigmoid(gender_output) > 0.5) else "Female"}')

    # race recognition
    race_label_translation = {
        0 : 'White',
        1 : 'Black',
        2 : 'Asian',
        3 : 'Indian',
        4 : 'Other'
    }
    print(f'Race: {race_label_translation[torch.argmax(race_output, dim=1).item()]}')

    # attribute recognition
    attribute_groups = {
            'Whole' : ['Attractive', 'Blurry', 'Chubby', 'Heavy_Makeup', 'Oval_Face', 'Pale_Skin', 'Male', 'Young'],
            'Hair' : ['Bald', 'Bangs', 'Black_Hair', 'Blond_Hair', 'Brown_Hair', 'Gray_Hair', 'Receding_Hairline', 'Straight_Hair', 'Wavy_Hair', 'Wearing_Hat'],
            'Eyes' : ['Arched_Eyebrows', 'Bags_Under_Eyes', 'Bushy_Eyebrows', 'Eyeglasses', 'Narrow_Eyes'],
            'Nose' : ['Big_Nose', 'Pointy_Nose'],
            'Cheek' : ['High_Cheekbones', 'Rosy_Cheeks', 'Wearing_Earrings', 'Sideburns'],
            'Mouth' : ['5_o_Clock_Shadow', 'Big_Lips', 'Mouth_Slightly_Open', 'Mustache', 'Wearing_Lipstick', 'No_Beard', 'Smiling', 'Goatee'],
            'Neck' : ['Wearing_Necklace', 'Wearing_Necktie', 'Double_Chin']
    }

    attribute_list = []
    for group_name in attribute_groups.keys():
        attributes = attribute_groups[group_name]
        attribute_list = attribute_list + attributes

    attribute_list = np.array(attribute_list)

    print('Attributes:')
    predicted_attributes = attribute_list[(torch.sigmoid(attribute_output) > 0.5).squeeze(0).cpu().numpy()]
    for attribute in predicted_attributes:
        print(attribute)
    
    # head pose estimation
    print('Head pose:')
    matrix = compute_rotation_matrix_from_ortho6d(head_pose_output)
    euler_angles = matrix_to_euler_angles(matrix)
    print(f'Roll: {euler_angles[0][0]}')
    print(f'Pitch: {euler_angles[0][1]}')
    print(f'Yaws: {euler_angles[0][2]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Inference for LiteMFace')
    parser.add_argument('--weights_path', type = str, default = os.path.join('data', 'models', 'LiteMFace_mobilevit_v3_b_scalar_weighted_dim_512', 'model.pth'))
    parser.add_argument('--img', type = str, default = os.path.join('data', 'images', '000012.jpg'))
    args = parser.parse_args()
    model = get_model(config, args.weights_path)

    model.eval()
    dummy_input = torch.randn(1, 3, 112, 112)

    # Calculate FLOPs
    flops = FlopCountAnalysis(model, dummy_input)

    # Calculate Parameters
    params = parameter_count(model)

    print(f"Total FLOPs: {flops.total() / 1e9:.3f} GFLOPs")
    print(f"Total Parameters: {params[''] / 1e6:.3f} M")    

    print_predictions(model, args.img)
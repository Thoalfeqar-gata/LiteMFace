import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import os
import numpy as np
import random
import pandas as pd
import torchvision.transforms.v2.functional as F_v2
from torchvision.io import decode_image
from torch.utils.data import Sampler
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

class MegaWeightedRandomSampler(Sampler):
    """
    Bypasses PyTorch's 2^24 multinomial limit by using 64-bit Numpy for CDF generation.
    """
    def __init__(self, weights, num_samples, replacement=True):
        # Convert to 64-bit float and normalize to sum to 1.0 (required by numpy)
        self.weights = np.array(weights, dtype=np.float64)
        self.weights /= self.weights.sum()
        self.num_samples = num_samples
        self.replacement = replacement

    def __iter__(self):
        # Generate all indices simultaneously in highly-optimized C
        indices = np.random.choice(
            len(self.weights), 
            size=self.num_samples, 
            replace=self.replacement, 
            p=self.weights
        )
        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples
    
def get_balanced_loader(
    datasets_dict: dict[str, list[torch.utils.data.Dataset]],
    batch_size: int,
    num_workers: int,
    epoch_size: int = None,
    task_sampling_weights: dict[str, float] = None,
):
    """

    This function returns a dataloader such that each task will have an equal probability of being chosen. 

    Args:
        datasets (dict): A dictionary of datasets for each task. 
                              Each dataset must have a get_sample_weight method defined.
        batch_size (int): How many samples per batch to load.
        num_workers (int): How many subprocesses to use for data loading.
        epoch_size (int): How many images to sample per epoch. 
        task_sampling_weights (dict): A dictionary of sampling weights for each task.
    
    Returns:
        dataloader (torch.utils.data.DataLoader): A dataloader with balanced loading of the datasets.                          
    """
    
    task_names = list(datasets_dict.keys())
    if task_sampling_weights is None:
        raw_weights = {t: 1.0 for t in task_names}
    else:
        raw_weights = {t: float(task_sampling_weights.get(t, 1.0)) for t in task_names}

    weight_sum = sum(raw_weights.values())
    norm_task_weights = {t: w / weight_sum for t, w in raw_weights.items()}

    task_sample_weights = []
    task_datasets = []
    for task_name in task_names:
        tw = norm_task_weights[task_name]
        if len(datasets_dict[task_name]) == 1:
            task_datasets.append(datasets_dict[task_name][0])
            task_sample_weights.append(datasets_dict[task_name][0].get_sample_weights() * tw)
        else:
            task_datasets.append(ConcatDataset(datasets_dict[task_name]))
            task_sample_weights.append(
                np.concatenate([d.get_sample_weights() for d in datasets_dict[task_name]])
                * (tw / len(datasets_dict[task_name]))
            )

    unified_dataset = ConcatDataset(task_datasets)
    sample_weights = np.concatenate(list(task_sample_weights))

    if epoch_size is None:
        epoch_size = len(unified_dataset)

    sampler = MegaWeightedRandomSampler(
        weights=sample_weights,
        num_samples=epoch_size,
        replacement=True,
    )

    loader = DataLoader(
        unified_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        sampler=sampler,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    return loader



class BaseDatasetClass(torch.utils.data.Dataset):
    """
        The base dataset class for all datasets
    """

    def __init__(self, dataset_dir, transform = None, return_name = False):
        super().__init__()

        self.images_dir = os.path.join(dataset_dir, 'Images')
        self.labels_df = pd.read_csv(os.path.join(dataset_dir, 'labels.csv'))
        self.transform = transform
        self.return_name = return_name

    def __getitem__(self, idx):
        raise NotImplementedError
    
    def get_sample_weights(self):
        raise NotImplementedError
    
    def __len__(self):
        return len(self.labels_df)

    # used for getting the default labels for each task and, optionally, the name of the database
    def get_default_labels(self):
        label = { # the default label is -1 because putting someting like None won't work in the torch.utils.data.DataLoader, and using something like float('nan') won't work with integer labels.
            'face_recognition' : -1,
            'emotion' : -1,
            'smooth_emotion' : torch.ones(7, dtype = torch.float32) * -1,
            'smooth_emotion_is_logit' : False,
            'age' : -1,
            'gender' : -1,
            'race' : -1,
            'attributes' : torch.ones(40, dtype = torch.int32) * -1, # place -1 for all the 40 attributes
            'pose' : torch.ones(3, dtype = torch.float32) * -999, # place -999 for all the 3 angles. We can't place -1 because it could be a valid angle.
            'landmarks_98' : torch.ones(98*2, dtype = torch.float32) * -1, # place -1 for all visibility landmarks
            'valid_mask_98' : torch.ones(98, dtype = torch.float32) * -1, # place -1 for all 98 mask labels
            'landmarks_68' : torch.ones(68*2, dtype = torch.float32) * -1, # place -1 for all landmarks
            'valid_mask_68' : torch.ones(68, dtype = torch.float32) * -1, # place -1 for all 68 mask label
            'landmarks_29' : torch.ones(29*2, dtype = torch.float32) * -1, # place -1 for all visibility landmarks
            'valid_mask_29' : torch.ones(29, dtype=torch.float32) * -1, # place -1 for all 29 mask labels
            'visibility' : torch.ones(29, dtype = torch.float32) * -1, # place -1 for all visibility labels
            'face_parsing' : torch.full((224,224), -1, dtype = torch.int8), # place -1 for non-parsing tasks
            'face_caption': torch.zeros(1152, dtype=torch.float16),
            'has_face_caption': False,
        }
        if self.return_name:
            label['dataset_name'] = self.__class__.__name__
        return label



###################################

#       Face Recognition

###################################

class FaceRecognitionClass(BaseDatasetClass):
    """
        The base class for all face recognition datasets.
    """

    def __init__(self, dataset_dir, transform = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
    
    def number_of_classes(self):
        return len(self.labels_df['label'].unique())
    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image_path = os.path.join(self.images_dir, filename)
        image = decode_image(image_path, mode = torchvision.io.image.ImageReadMode.RGB)
        
        if self.transform:
            image = self.transform(image)

        label = self.get_default_labels()
        label['face_recognition'] = self.labels_df['label'][idx]

        return image, label

    def get_sample_weights(self):
        """
            Face recognition datasets will not be balanced.
            This method returns an equal weight for each sample to be combined in the get_balanced_loader method.
        """
        sample_weights = np.ones(len(self.labels_df))
        return sample_weights / sample_weights.sum()

class Glint360k(FaceRecognitionClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'glint360k'), transform = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)

class MS1MV2(FaceRecognitionClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'ms1mv2'), transform = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)

class VGGFace(FaceRecognitionClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'VGG-Face'), transform = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)

class CasiaWebFace(FaceRecognitionClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'Casia webface'), transform = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)



###################################

#       Face Verification

###################################

class FaceVerificationClass(BaseDatasetClass):
    """
        The base class for all face verification datasets.
    """
    def __init__(self, dataset_dir, transform = None):
        super().__init__(dataset_dir, transform)
    
    def __getitem__(self, idx):
        image1 = self.labels_df['image1'][idx]
        image2 = self.labels_df['image2'][idx]
        same = self.labels_df['same'][idx]

        image1 = decode_image(os.path.join(self.images_dir, image1), mode = torchvision.io.image.ImageReadMode.RGB)
        image2 = decode_image(os.path.join(self.images_dir, image2), mode = torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image1 = self.transform(image1)
            image2 = self.transform(image2)

        return (image1, image2), same

class CFPFP(FaceVerificationClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'cfp_fp'), transform = None):
        super().__init__(dataset_dir, transform)

class CFPFF(FaceVerificationClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'cfp_ff'), transform = None):
        super().__init__(dataset_dir, transform)

class CALFW(FaceVerificationClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'calfw'), transform = None):
        super().__init__(dataset_dir, transform)

class CPLFW(FaceVerificationClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'cplfw'), transform = None):
        super().__init__(dataset_dir, transform)

class LFW(FaceVerificationClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'lfw'), transform = None):
        super().__init__(dataset_dir, transform)

class AgeDB30(FaceVerificationClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'agedb30'), transform = None):
        super().__init__(dataset_dir, transform)

class VGG2FP(FaceVerificationClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face recognition', 'vgg2_fp'), transform = None):
        super().__init__(dataset_dir, transform)



###################################

#       Emotion Recognition

###################################

class AffectNet(BaseDatasetClass):

    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'emotion recognition', 'AffectNet'), subset = 'combined', transform = None, emotion_embs_path = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)

        if subset != None: # Either train, test, or combined (train + test).
            if subset != 'combined':
                self.labels_df = self.labels_df[self.labels_df['split'] == subset]

            self.labels_df.reset_index(drop = True, inplace = True)
        
        self.emotion_embs = (
            torch.from_numpy(np.load(emotion_embs_path))
            if emotion_embs_path is not None
            else None
        )

    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image_path = os.path.join(self.images_dir, filename)
        image = decode_image(image_path, mode = torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image = self.transform(image)

        label = self.get_default_labels()
        label['emotion'] = self.labels_df['label'][idx]
        
        if self.emotion_embs is not None:
            label['face_caption'] = self.emotion_embs[int(label['emotion'])]
            label['has_face_caption'] = True
    
        smooth_emotion = torch.tensor(np.array(self.labels_df.iloc[idx][['0', '1', '2', '3', '4', '5', '6']], dtype = np.float32))
        label['smooth_emotion'] = smooth_emotion
        label['smooth_emotion_is_logit'] = True
        return image, label

    def get_sample_weights(self):
        """
            Returns the weight of each sample in this dataset such that it balances the classes.
            Classes with low samples get a higher weight.
            The final weight must sum to 1.
        """

        label_counts = self.labels_df['label'].value_counts().sort_index()
        class_weights = len(self.labels_df) / label_counts
        sample_weights = self.labels_df['label'].map(class_weights).to_numpy()
        return sample_weights / sample_weights.sum()


class RAFDB(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'emotion recognition', 'RAF_DB'), subset = 'train', transform = None, emotion_embs_path = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
        if subset != None: 
            self.labels_df = self.labels_df[self.labels_df['split'] == subset]
            self.labels_df.reset_index(drop = True, inplace = True)

        self.emotion_embs = (
            torch.from_numpy(np.load(emotion_embs_path))
            if emotion_embs_path is not None
            else None
        )
    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image_path = os.path.join(self.images_dir, filename)
        image = decode_image(image_path, mode = torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image = self.transform(image)

        label = self.get_default_labels()
        label['emotion'] = self.labels_df['label'][idx]
        
        if self.emotion_embs is not None:
            label['face_caption'] = self.emotion_embs[int(label['emotion'])]
            label['has_face_caption'] = True
    
        smooth_emotion = torch.tensor(np.array(self.labels_df.iloc[idx][['0', '1', '2', '3', '4', '5', '6']], dtype = np.float32))
        label['smooth_emotion'] = smooth_emotion
        label['smooth_emotion_is_logit'] = True
        return image, label

    def get_sample_weights(self):
        """
            Returns the weight of each sample in this dataset such that it balances the classes.
            Classes with low samples get a higher weight.
            The final weight must sum to 1.
        """

        label_counts = self.labels_df['label'].value_counts().sort_index()
        class_weights = len(self.labels_df) / label_counts
        sample_weights = self.labels_df['label'].map(class_weights).to_numpy()
        return sample_weights / sample_weights.sum()


class FERPlus(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'emotion recognition', 'FERPlus'), subset = 'combined', transform = None, emotion_embs_path = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)

        if subset != None: # Either train, test, or combined (train + test).
            if subset != 'combined':
                self.labels_df = self.labels_df[self.labels_df['split'] == subset]

            self.labels_df.reset_index(drop = True, inplace = True)

        self.emotion_embs = (
            torch.from_numpy(np.load(emotion_embs_path))
            if emotion_embs_path is not None
            else None
        )
    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image_path = os.path.join(self.images_dir, filename)
        image = decode_image(image_path, mode = torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image = self.transform(image)

        label = self.get_default_labels()
        smooth_emotion = torch.tensor(
            np.array(self.labels_df.iloc[idx][['0', '1', '2', '3', '4', '5', '6']], dtype=np.float32)
        )
        vote_sum = smooth_emotion.sum()
        if vote_sum > 0:
            label['smooth_emotion'] = smooth_emotion / vote_sum
            label['emotion'] = torch.argmax(smooth_emotion).item()
        else:
            hard_lbl = int(self.labels_df['label'][idx])
            one_hot = torch.zeros(7, dtype=torch.float32)
            one_hot[hard_lbl] = 1.0
            label['smooth_emotion'] = one_hot
            label['emotion'] = hard_lbl
        label['smooth_emotion_is_logit'] = False
        
        if self.emotion_embs is not None:
            label['face_caption'] = self.emotion_embs[int(label['emotion'])]
            label['has_face_caption'] = True

        return image, label

    def get_sample_weights(self):
        """
            Returns the weight of each sample in this dataset such that it balances the classes.
            Classes with low samples get a higher weight.
            The final weight must sum to 1.
        """

        label_counts = self.labels_df['label'].value_counts().sort_index()
        class_weights = len(self.labels_df) / label_counts
        sample_weights = self.labels_df['label'].map(class_weights).to_numpy()
        return sample_weights / sample_weights.sum()


###################################

#       Age, Gender, and Race Recognition

###################################

class AgeDB(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'age gender and race estimation', 'AgeDB'), transform = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image = decode_image(os.path.join(self.images_dir, filename), mode = torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image = self.transform(image)
        
        age = self.labels_df['age'][idx]
        gender = self.labels_df['gender'][idx]

        label = self.get_default_labels()
        label['age'] = age
        label['gender'] = gender

        return image, label
    
    def get_sample_weights(self):
        """
            Returns the weight of each sample such that it balances the males and females. Age is not balanced
            The final weight must sum to 1.
        """

        label_counts = self.labels_df['gender'].value_counts().sort_index()
        class_weights = len(self.labels_df) / label_counts
        sample_weights = self.labels_df['gender'].map(class_weights).to_numpy()
        return sample_weights / sample_weights.sum()



class MORPH(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'age gender and race estimation', 'MORPH'), transform = None, subset = 'combined', **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
        if subset != None: # Can be 'train', 'test', or 'validation'
            if subset == 'combined':
                self.labels_df = pd.concat([self.labels_df[self.labels_df['split'] == 'train'], self.labels_df[self.labels_df['split'] == 'validation']])
            else:
                self.labels_df = self.labels_df[self.labels_df['split'] == subset]
            self.labels_df.reset_index(drop = True, inplace = True)

    def __getitem__(self, index):
        filename = self.labels_df['filename'][index]
        image = decode_image(os.path.join(self.images_dir, filename), mode = torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image = self.transform(image)

        age = self.labels_df['age'][index]
        gender = self.labels_df['gender'][index]
        label = self.get_default_labels()
        label['age'] = age
        label['gender'] = gender

        return image, label

    def get_sample_weights(self):
        """
            Returns the weight of each sample such that it balances the males and females.
            The final weight must sum to 1.
        """

        label_counts = self.labels_df['gender'].value_counts().sort_index()
        class_weights = len(self.labels_df) / label_counts
        sample_weights = self.labels_df['gender'].map(class_weights).to_numpy()
        return sample_weights / sample_weights.sum()


class UTKFace(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'age gender and race estimation', 'UTKFace'), transform = None, subset = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
        if subset != None: # Can be either 'train' or 'test'
            self.labels_df = self.labels_df[self.labels_df['split'] == subset]
            self.labels_df.reset_index(drop = True, inplace = True)
    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image = decode_image(os.path.join(self.images_dir, filename), mode = torchvision.io.image.ImageReadMode.RGB)
        
        if self.transform:
            image = self.transform(image)

        age = self.labels_df['age'][idx]
        gender = self.labels_df['gender'][idx]
        race = self.labels_df['race'][idx]
        label = self.get_default_labels()
        label['age'] = age
        label['gender'] = gender
        label['race'] = race

        return image, label
    
    def get_sample_weights(self):
        """
            Returns the weight of each sample such that it balanced both the race and the gender.
            The final weight must sum to 1.
        """

        gender_label_counts = self.labels_df['gender'].value_counts().sort_index()
        gender_class_weights = len(self.labels_df) / gender_label_counts
        gender_sample_weights = self.labels_df['gender'].map(gender_class_weights).to_numpy()

        race_label_counts = self.labels_df['race'].value_counts().sort_index()
        race_class_weights = len(self.labels_df) / race_label_counts
        race_sample_weights = self.labels_df['race'].map(race_class_weights).to_numpy()

        sample_weights = gender_sample_weights * race_sample_weights
        return sample_weights / sample_weights.sum()




class FairFace(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'age gender and race estimation', 'FairFace'), transform = None, subset = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
        if subset != None: # Can be either 'train' or 'test'
            self.labels_df = self.labels_df[self.labels_df['split'] == subset]
            self.labels_df.reset_index(drop = True, inplace = True)

        # Age mapping
        self.age_map = {
            '0-2': 0,
            '3-9': 1,
            '9-Mar': 1,   # Catches the Excel bug for 3-9
            '10-19': 2,
            '19-Oct': 2,  # Catches the Excel bug for 10-19
            '20-29': 3,
            '30-39': 4,
            '40-49': 5,
            '50-59': 6,
            '60-69': 7,
            '70+': 8,
            'more than 70': 8 # Sometimes appears in variants of the dataset
        } 

    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image = decode_image(os.path.join(self.images_dir, filename), mode = torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image = self.transform(image)
        gender = self.labels_df['gender'][idx]
        race = self.labels_df['race'][idx]
        label = self.get_default_labels()
        label['gender'] = gender
        label['race'] = race
        # label['age_group'] = self.age_map[self.labels_df['age range'][idx]]

        return image, label 

    def get_sample_weights(self):
        """
            Returns the weight of each sample such that it balances both the race and the gender.
            The final weight must sum to 1.
        """

        gender_label_counts = self.labels_df['gender'].value_counts().sort_index()
        gender_class_weights = len(self.labels_df) / gender_label_counts
        gender_sample_weights = self.labels_df['gender'].map(gender_class_weights).to_numpy()

        race_label_counts = self.labels_df['race'].value_counts().sort_index()
        race_class_weights = len(self.labels_df) / race_label_counts
        race_sample_weights = self.labels_df['race'].map(race_class_weights).to_numpy()

        sample_weights = gender_sample_weights * race_sample_weights
        return sample_weights / sample_weights.sum()


class IMDB_WIKI(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'age gender and race estimation', 'IMDB_WIKI'), transform = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image = decode_image(os.path.join(self.images_dir, filename), mode = torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image = self.transform(image)

        gender = self.labels_df['gender'][idx]
        age = self.labels_df['age'][idx]

        label = self.get_default_labels()
        label['gender'] = gender
        label['age'] = age

        return image, label

    def get_sample_weights(self):
        """
            Returns the weight of each sample such that it balances the gender.
            The final weight must sum to 1.
        """
        label_counts = self.labels_df['gender'].value_counts().sort_index()
        class_weights = len(self.labels_df) / label_counts
        sample_weights = self.labels_df['gender'].map(class_weights).to_numpy()
        return sample_weights / sample_weights.sum()



###################################

#       Attribute recognition

###################################

class CelebA(BaseDatasetClass):
    def __init__(
        self,
        dataset_dir=os.path.join('data', 'datasets', 'attribute recognition', 'CelebA'),
        transform=None,
        subset='combined',
        attr_embs_path=None,
        attr_names_path=None,
        **kwargs,
    ):
        super().__init__(dataset_dir, transform, **kwargs)
        if subset != None:
            if subset == 'combined':
                self.labels_df = pd.concat([
                    self.labels_df[self.labels_df['split'] == 'train'],
                    self.labels_df[self.labels_df['split'] == 'validation'],
                ])
            else:
                self.labels_df = self.labels_df[self.labels_df['split'] == subset]
            self.labels_df.reset_index(drop=True, inplace=True)

        self.attribute_groups = {
            'Whole': ['Attractive', 'Blurry', 'Chubby', 'Heavy_Makeup', 'Oval_Face', 'Pale_Skin', 'Male', 'Young'],
            'Hair': ['Bald', 'Bangs', 'Black_Hair', 'Blond_Hair', 'Brown_Hair', 'Gray_Hair', 'Receding_Hairline', 'Straight_Hair', 'Wavy_Hair', 'Wearing_Hat'],
            'Eyes': ['Arched_Eyebrows', 'Bags_Under_Eyes', 'Bushy_Eyebrows', 'Eyeglasses', 'Narrow_Eyes'],
            'Nose': ['Big_Nose', 'Pointy_Nose'],
            'Cheek': ['High_Cheekbones', 'Rosy_Cheeks', 'Wearing_Earrings', 'Sideburns'],
            'Mouth': ['5_o_Clock_Shadow', 'Big_Lips', 'Mouth_Slightly_Open', 'Mustache', 'Wearing_Lipstick', 'No_Beard', 'Smiling', 'Goatee'],
            'Neck': ['Wearing_Necklace', 'Wearing_Necktie', 'Double_Chin'],
        }

        self.attr_embs_path = attr_embs_path
        self.attr_embs = None  # Lazy-opened per worker for multiprocessing safety
        self.emb_indices = None

        if attr_embs_path is not None:
            if attr_names_path is None:
                attr_names_path = os.path.join(os.path.dirname(attr_embs_path), 'celeba_attr_filenames.npy')
            saved_names = np.load(attr_names_path)
            name_to_idx = {str(n): i for i, n in enumerate(saved_names)}
            self.emb_indices = np.array(
                [name_to_idx[str(fn)] for fn in self.labels_df['filename']],
                dtype=np.int64,
            )

    def get_cut_indices(self):
            cut_indices = [0]
            for value in self.attribute_groups.values():
                cut_indices.append(len(value) + cut_indices[-1])
            return cut_indices

    def get_sample_weights(self):
        sample_weights = np.ones(len(self.labels_df))
        return sample_weights / sample_weights.sum()

    def get_attribute_weights(self):
        labels = self.labels_df.iloc[:, 1:-1].replace(-1, 0)
        pos_counts = labels.sum()
        neg_counts = len(self.labels_df) - pos_counts
        pos_weights = neg_counts / (pos_counts + 1e-6)
        return torch.tensor(pos_weights.values, dtype=torch.float32)
    
    def __getitem__(self, idx):
        if self.attr_embs_path is not None and self.attr_embs is None:
            self.attr_embs = np.load(self.attr_embs_path, mmap_mode='r')

        filename = self.labels_df['filename'][idx]
        image = decode_image(os.path.join(self.images_dir, filename), mode=torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image = self.transform(image)

        label = self.get_default_labels()
        raw_attrs = self.labels_df.iloc[idx, 1:-1].values
        label['attributes'] = torch.tensor((raw_attrs > 0).astype(np.uint8), dtype=torch.uint8)

        if self.attr_embs is not None:
            emb = np.array(self.attr_embs[self.emb_indices[idx]], copy=True)
            label['face_caption'] = torch.from_numpy(emb).to(torch.float16)
            label['has_face_caption'] = True

        return image, label



###################################

#       Head Pose Estimation

###################################

class W300LP(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'head pose estimation', '300W_LP'), transform = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image = decode_image(os.path.join(self.images_dir, filename), mode = torchvision.io.image.ImageReadMode.RGB)
        label = self.get_default_labels()
        label['pose'] = torch.tensor(np.array(self.labels_df.iloc[idx, 1:].values, dtype = np.float32), dtype = torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, label
    
    def get_sample_weights(self):
        """
            This dataset will not be balanced since it represents a continuous range of angles for the head pose.
            This method returns an equal weight for each sample to be combined in the get_balanced_loader method.
        """
        sample_weights = np.ones(len(self.labels_df))
        return sample_weights / sample_weights.sum()


class BIWI(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'head pose estimation', 'BIWI'), transform = None, **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image = decode_image(os.path.join(self.images_dir, filename), mode=torchvision.io.image.ImageReadMode.RGB)

        if self.transform:
            image = self.transform(image)

        label = self.get_default_labels()
        label['pose'] = torch.tensor(np.array(self.labels_df.iloc[idx, 1:].values, dtype = np.float32), dtype = torch.float32)

        return image, label
    
    def get_sample_weights(self):
        """
            This dataset will not be balanced since it represents a continuous range of angles for the head pose.
            This method returns an equal weight for each sample to be combined in the get_balanced_loader method.
        """
        sample_weights = np.ones(len(self.labels_df))
        return sample_weights / sample_weights.sum()


#####################

# Landmark detection

#####################

class W300(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'landmark detection', '300W'), transform = None, subset = 'train', **kwargs):
        """
            This is a dataset class for the 300W dataset.
            The subset can be either 'train', 'full' (testing), 'common' (testing), or 'challenge' (testing).
        """
        super().__init__(dataset_dir, transform, **kwargs)

        if subset == 'train':
            self.labels_df = self.labels_df[self.labels_df['split'] == subset]
            self.labels_df.reset_index(drop = True, inplace = True)
            self.subset = 'train'

        elif subset == 'full':
            self.labels_df = self.labels_df[np.logical_or(self.labels_df['test_type'] == 'common',  self.labels_df['test_type'] == 'challenge')]
            self.labels_df.reset_index(drop = True, inplace = True)
            self.subset = 'test'

        elif subset == 'common' or subset == 'challenge':
            self.labels_df = self.labels_df[self.labels_df['test_type'] == subset]
            self.labels_df.reset_index(drop = True, inplace = True)
            self.subset = 'test'


    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image = decode_image(os.path.join(self.images_dir, filename), mode=torchvision.io.image.ImageReadMode.RGB)
        _, orig_h, orig_w = image.shape

        landmarks = np.array(self.labels_df.iloc[idx, 1:-2].values, dtype=np.float32).reshape(-1, 2)

        if self.transform and self.subset == 'train':
            image, valid_mask_68 = self.apply_dynamic_erasing(image, landmarks)
            image = image.permute(1, 2, 0).numpy()
            augmented = self.transform(image=image, keypoints=landmarks)
            image = augmented['image']  # Tensor of shape (C, out_h, out_w)
            landmarks = np.array(augmented['keypoints'], dtype=np.float32)

            _, out_h, out_w = image.shape
            in_bounds = (
                (landmarks[:, 0] >= 0.0) & (landmarks[:, 0] < out_w) &
                (landmarks[:, 1] >= 0.0) & (landmarks[:, 1] < out_h)
            )
            valid_mask_68 = valid_mask_68 * torch.from_numpy(in_bounds.astype(np.float32))
            norm_w, norm_h = float(out_w), float(out_h)

        elif self.transform and self.subset == 'test':
            image = self.transform(image)
            norm_w, norm_h = float(orig_w), float(orig_h)
        else:
            norm_w, norm_h = float(orig_w), float(orig_h)

        landmarks = landmarks.copy()
        landmarks[:, 0] = (landmarks[:, 0] + 0.5) / norm_w
        landmarks[:, 1] = (landmarks[:, 1] + 0.5) / norm_h

        label = self.get_default_labels()
        label['landmarks_68'] = torch.clamp(torch.tensor(landmarks.reshape(-1), dtype=torch.float32), min=0.0, max=1.0)

        if self.subset == 'train':
            label['valid_mask_68'] = valid_mask_68

        return image, label

    def apply_dynamic_erasing(self, image, landmarks, p=0.35, scale=(0.02, 0.12)):
            _, H, W = image.shape
            valid_mask = torch.ones(len(landmarks), device=image.device)

            if random.random() > p:
                return image, valid_mask

            area = H * W
            target_area = random.uniform(scale[0], scale[1]) * area
            aspect_ratio = random.uniform(0.3, 3.3)
            h = int(round((target_area * aspect_ratio) ** 0.5))
            w = int(round((target_area / aspect_ratio) ** 0.5))

            if w < W and h < H:
                y1 = random.randint(0, H - h)
                x1 = random.randint(0, W - w)
                image[:, y1:y1 + h, x1:x1 + w] = torch.randint(
                    0, 256, (image.shape[0], h, w), dtype=image.dtype, device=image.device
                )

            return image, valid_mask

    def get_sample_weights(self):
        """
            This dataset will not be balanced since it represents a continuous range of points for the landmarks.
            This method returns an equal weight for each sample to be combined in the get_balanced_loader method.
        """
        sample_weights = np.ones(len(self.labels_df))
        return sample_weights / sample_weights.sum()


class WFLW(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'landmark detection', 'WFLW'), transform = None, subset = 'train', **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
        self.labels_df = self.labels_df[self.labels_df['split'] == subset]
        self.labels_df.reset_index(drop = True, inplace = True)
        self.subset = subset
    
    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        image = decode_image(os.path.join(self.images_dir, filename), mode=torchvision.io.image.ImageReadMode.RGB)
        _, orig_h, orig_w = image.shape

        landmarks = np.array(self.labels_df.iloc[idx, 1:-1].values, dtype=np.float32).reshape(-1, 2)
        
        if self.transform and self.subset == 'train':
            image, valid_mask_98 = self.apply_dynamic_erasing(image, landmarks)
            image = image.permute(1, 2, 0).numpy()
            augmented = self.transform(image=image, keypoints=landmarks)
            image = augmented['image']  # Tensor of shape (C, out_h, out_w)
            landmarks = np.array(augmented['keypoints'], dtype=np.float32)

            _, out_h, out_w = image.shape
            in_bounds = (
                (landmarks[:, 0] >= 0.0) & (landmarks[:, 0] < out_w) &
                (landmarks[:, 1] >= 0.0) & (landmarks[:, 1] < out_h)
            )
            valid_mask_98 = valid_mask_98 * torch.from_numpy(in_bounds.astype(np.float32))
            norm_w, norm_h = float(out_w), float(out_h)

        elif self.transform and self.subset == 'test':
            image = self.transform(image)
            norm_w, norm_h = float(orig_w), float(orig_h)
        else:
            norm_w, norm_h = float(orig_w), float(orig_h)

        landmarks = landmarks.copy()
        landmarks[:, 0] = (landmarks[:, 0] + 0.5) / norm_w
        landmarks[:, 1] = (landmarks[:, 1] + 0.5) / norm_h

        label = self.get_default_labels()
        label['landmarks_98'] = torch.clamp(torch.tensor(landmarks.reshape(-1), dtype=torch.float32), min=0.0, max=1.0)

        if self.subset == 'train':
            label['valid_mask_98'] = valid_mask_98

        return image, label

    def apply_dynamic_erasing(self, image, landmarks, p=0.35, scale=(0.02, 0.12)):
            _, H, W = image.shape
            valid_mask = torch.ones(len(landmarks), device=image.device)

            if random.random() > p:
                return image, valid_mask

            area = H * W
            target_area = random.uniform(scale[0], scale[1]) * area
            aspect_ratio = random.uniform(0.3, 3.3)
            h = int(round((target_area * aspect_ratio) ** 0.5))
            w = int(round((target_area / aspect_ratio) ** 0.5))

            if w < W and h < H:
                y1 = random.randint(0, H - h)
                x1 = random.randint(0, W - w)
                image[:, y1:y1 + h, x1:x1 + w] = torch.randint(
                    0, 256, (image.shape[0], h, w), dtype=image.dtype, device=image.device
                )

            return image, valid_mask

    def get_sample_weights(self):
        """
            This dataset will not be balanced since it represents a continuous range of points for the landmarks.
            This method returns an equal weight for each sample to be combined in the get_balanced_loader method.
        """
        sample_weights = np.ones(len(self.labels_df))
        return sample_weights / sample_weights.sum()


#####################

# Visibility Detection

#####################

class COFW(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'visibility detection', 'COFW'), transform = None, subset = 'train', **kwargs):
        super().__init__(dataset_dir, transform, **kwargs)
        self.labels_df = self.labels_df[self.labels_df['split'] == subset]
        self.labels_df.reset_index(drop = True, inplace = True)
        self.subset = subset
    
    def __getitem__(self, idx):
            filename = self.labels_df['filename'][idx]
            image = decode_image(os.path.join(self.images_dir, filename), mode = torchvision.io.image.ImageReadMode.RGB)
            _, orig_h, orig_w = image.shape
            
            # Reshape to (29, 2) for Albumentations
            landmarks = np.array(self.labels_df.iloc[idx, 1:1 + 29*2].values, dtype = np.float32).reshape(-1, 2)
            visibility = np.array(self.labels_df.iloc[idx, 1 + 29*2 : 1 + 29*3].values, dtype = np.float32)
            
            if self.transform and self.subset == 'train':
                image = image.permute(1, 2, 0).numpy()
                augmented = self.transform(image = image, keypoints = landmarks)
                image = augmented['image']
                landmarks = np.array(augmented['keypoints'], dtype = np.float32)
                _, out_h, out_w = image.shape
                in_bounds = (
                    (landmarks[:, 0] >= 0.0) & (landmarks[:, 0] < out_w) &
                    (landmarks[:, 1] >= 0.0) & (landmarks[:, 1] < out_h)
                )
                valid_mask_29 = torch.from_numpy(in_bounds.astype(np.float32))
                norm_w, norm_h = float(out_w), float(out_h)
                
            elif self.transform and self.subset == 'test':
                image = self.transform(image)
                norm_w, norm_h = float(orig_w), float(orig_h)
            else:
                norm_w, norm_h = float(orig_w), float(orig_h)
                
            landmarks = landmarks.copy()
            landmarks[:, 0] = (landmarks[:, 0] + 0.5) / norm_w
            landmarks[:, 1] = (landmarks[:, 1] + 0.5) / norm_h
    
            label = self.get_default_labels()
            label['landmarks_29'] = torch.clamp(torch.tensor(landmarks.reshape(-1), dtype=torch.float32), min=0.0, max=1.0)
            label['visibility'] = torch.tensor(visibility, dtype = torch.float32)

            if self.subset == 'train':
                label['valid_mask_29'] = valid_mask_29
                
            return image, label


    def get_sample_weights(self):
        """
            This dataset will not be balanced since it represents a continuous range of points for the visibility.
            This method returns an equal weight for each sample to be combined in the get_balanced_loader method.
        """
        sample_weights = np.ones(len(self.labels_df))
        return sample_weights / sample_weights.sum()

    def get_pos_weight(self):
        """
            Returns the pos_weight for BCEWithLogitsLoss.
            Formula: Negative_Count / Positive_Count
            """
        # 1. Count positives.
        visibility_labels = self.labels_df.iloc[:, 1 + 29*2 : 1 + 29*3]
        
        visible_counts = (visibility_labels == 0).sum()
        occluded_counts = (visibility_labels == 1).sum()
        # 2. Calculate Ratio
        pos_weights = visible_counts / (occluded_counts + 1e-6)  # Add epsilon to avoid division by zero
        
        
        # Return as tensor
        return torch.tensor(pos_weights.values, dtype=torch.float32)



#####################

# Face Parsing

#####################

class CelebAMaskHQ(BaseDatasetClass):
    def __init__(self, dataset_dir = os.path.join('data', 'datasets', 'face parsing', 'CelebAMask-HQ'), transform = None, subset = 'combined', **kwargs):
        """
            Dataset class for CelebAMask-HQ face parsing (19 classes: 0 = background, 1..18 = facial parts).
            The subset can be 'train', 'validation', 'test', or 'combined' (train + validation).
        """
        super().__init__(dataset_dir, transform, **kwargs)
        self.masks_dir = os.path.join(dataset_dir, 'Masks')

        if subset is not None: # Can be 'train', 'validation', 'test', or 'combined'
            if subset == 'combined':
                self.labels_df = pd.concat([
                    self.labels_df[self.labels_df['split'] == 'train'],
                    self.labels_df[self.labels_df['split'] == 'validation']
                ])
            else:
                self.labels_df = self.labels_df[self.labels_df['split'] == subset]
            self.labels_df.reset_index(drop = True, inplace = True)

        self.subset = subset
        self.is_train = subset in ('train', 'combined', None)

        # Class order: 0 = background, 1..18 = facial parts
        self.classes = [
            'background', 'skin', 'l_brow', 'r_brow', 'l_eye', 'r_eye', 'eye_g',
            'l_ear', 'r_ear', 'ear_r', 'nose', 'mouth', 'u_lip',
            'l_lip', 'neck', 'neck_l', 'cloth', 'hair', 'hat'
        ]
        # Symmetric left/right class ID pairs to swap during horizontal flip
        # (l_brow <-> r_brow), (l_eye <-> r_eye), (l_ear <-> r_ear)
        self.flip_pairs = [(2, 3), (4, 5), (7, 8)]

    def apply_horizontal_flip(self, image, mask, p = 0.5):
        """
            Horizontally flips image (C, H, W) and mask (H, W) together,
            and swaps symmetric left/right class IDs in the mask.
        """
        if random.random() < p:
            image = torch.flip(image, dims = [2])
            mask = np.ascontiguousarray(mask[:, ::-1])
            swapped = mask.copy()
            for left_id, right_id in self.flip_pairs:
                swapped[mask == left_id] = right_id
                swapped[mask == right_id] = left_id
            mask = swapped
        return image, mask

    def __getitem__(self, idx):
        filename = self.labels_df['filename'][idx]
        mask_filename = self.labels_df['mask'][idx] if 'mask' in self.labels_df.columns else filename.replace('.jpg', '.png')

        image = decode_image(os.path.join(self.images_dir, filename), mode = torchvision.io.image.ImageReadMode.RGB)
        mask = decode_image(os.path.join(self.masks_dir, mask_filename), mode = torchvision.io.image.ImageReadMode.GRAY).squeeze(0).numpy()

        if self.transform and self.is_train:
            image, mask = self.apply_horizontal_flip(image, mask, p = 0.5)
            image = image.permute(1, 2, 0).numpy()
            augmented = self.transform(image = image, mask = mask)
            image = augmented['image']
            mask = augmented['mask']
        elif self.transform and not self.is_train:
            # Resize/normalize image only; keep mask at native 512x512 for evaluation
            image = self.transform(image)

        label = self.get_default_labels()
        if isinstance(mask, torch.Tensor):
            label['face_parsing'] = mask.to(dtype = torch.int8)
        else:
            label['face_parsing'] = torch.from_numpy(np.ascontiguousarray(mask)).to(dtype = torch.int8)

        return image, label

    def get_sample_weights(self):
        """
            Per-class pixel imbalance is handled by the loss function (CE + Dice).
            Returns equal weight for each sample to be combined in get_balanced_loader.
        """
        sample_weights = np.ones(len(self.labels_df))
        return sample_weights / sample_weights.sum()

#####################
# Face Captioning
#####################

class FaceCaption(BaseDatasetClass):
    def __init__(
        self,
        dataset_dir=os.path.join('data', 'datasets', 'face caption', 'data'),
        transform=None,
        **kwargs,
    ):
        super().__init__(dataset_dir, transform, **kwargs)
        self.emb_path = os.path.join(dataset_dir, 'embeddings.npy')
        self.embs = None  # Lazy-opened per worker for multiprocessing safety

    def __getitem__(self, idx):
            if self.embs is None:
                self.embs = np.load(self.emb_path, mmap_mode='r')

            for _ in range(5):
                filename = self.labels_df['filename'][idx]
                image_path = os.path.join(self.images_dir, filename)
                try:
                    image = decode_image(image_path, mode=torchvision.io.image.ImageReadMode.RGB)
                    break
                except Exception:
                    idx = random.randint(0, len(self.labels_df) - 1)

            if self.transform:
                image = self.transform(image)

            label = self.get_default_labels()
            label['face_caption'] = torch.from_numpy(np.array(self.embs[idx], copy=True)).to(torch.float16)
            label['has_face_caption'] = True

            return image, label

    def get_sample_weights(self):
        sample_weights = np.ones(len(self.labels_df))
        return sample_weights / sample_weights.sum()
import os
config = {
    'output_folder_name' : 'multitask_mobilevit_v3_b_face_emotion_age_gender_race_attribute_pose_LiteMFace_scalar_weighted_dim_512',
    'backbone_name' : 'mobilevit_v3_b',
    'compile_model' : True, # whether to compile the model with torch.compile. If True, it will attempt to compile the model and print a message if successful. If False, it will skip compilation.
    'pretrained_backbone_path' : None,
    'pretrained_face_recognition_subnet_path' : None,
    'pretrained_margin_head_path' : None,
    'multiscale_fusion_type' : 'scalar_weighted', # can be either 'hierarchical', 'cascading', 'scalar_weighted', or 'no_fusion'.
    'head_type' : 'adaface',
    'embedding_dim' : 512, # for face recognition
    'fusion_out_channel_dim' : 512, # for the shared multiscale fusion
    'margin' : 0.4,
    'scale' : 64,
    'h' : 0.333,
    't_alpha' : 0.99,
    'optimizer' : 'adamw',
    'learning_rate' : 5e-4,
    'backbone_lr_multiplier' : 1.0/10.0,
    'weight_decay' : 0.05,
    'gradient_clip_val' : 1.0,
    'scheduler' : 'cosine', # can be cosine, multistep, or cosine_restart
    'cosine_restart_start' : 15, # for cosine restart scheduler
    'cosine_restart_mult' : 10, # for cosine restart scheduler
    'max_epochs' : 45,
    'epoch_size' : 2_000_000,
    'start_factor' : 1e-3, # for linear warmup with cosine annealing
    'min_lr' : 5e-7,
    'step_scheduler_milestones' : [10, 25, 70], # for multistep learning rate scheduler
    'warmup_epochs' : 10,
    'freeze_backbone_epochs' : 6,
    'task_weights' : {
        'face_recognition' : 1,
        'emotion_recognition' : 1,
        'age_estimation' : 1,
        'gender_recognition' : 1,
        'race_recognition' : 1,
        'attribute_recognition' : 1,
        'head_pose_estimation' : 500,
    },
    'loss_weighing_type' : 'uncertainty',
    'batch_size' : 512,
    'accumulate_grad_batches' : 1,
    'precision' : 'bf16-mixed',
    'num_workers' : 12,
}
import math
import scipy
import numpy as np
from sympy import Tuple
from sympy import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


#################################################

#   Age Estimation deep label distribution loss

#################################################

def label_to_gaussian(label, min_age, max_age, sigma):

    ages = torch.arange(min_age, max_age + 1, device=label.device).float().view(1, -1)
    label = label.view(-1, 1).float()
    
    # Calculate Gaussian
    squared_diff = torch.pow(ages - label, 2)
    distribution = torch.exp(-squared_diff / (2 * sigma ** 2))
    
    # Normalize with epsilon for safety
    distribution = distribution / (torch.sum(distribution, dim=1, keepdim=True) + 1e-10)
    
    return distribution

def dldl_loss(logits, target, min_age=0, max_age=101, sigma=2.0, l1_weight=1.0):
    # 1. Calc Probabilities
    log_probs = F.log_softmax(logits, dim=1) 
    probs = torch.exp(log_probs)
    
    # 2. Target Dist
    target_distribution = label_to_gaussian(target, min_age, max_age, sigma)
    
    # 3. KL Loss
    loss_kl = F.kl_div(log_probs, target_distribution, reduction='batchmean')
    
    # 4. Expectation L1
    # Create ages vector consistent with logits dimension
    ages = torch.arange(min_age, max_age + 1, device=logits.device).float()
    
    # Verify shape consistency (Optional debugging)
    if logits.size(1) != len(ages):
        raise ValueError(f"Logits classes {logits.size(1)} != Age range {len(ages)}")

    expectation = torch.sum(probs * ages, dim=1)
    loss_l1 = F.l1_loss(expectation, target.float())
    
    return loss_kl + (l1_weight * loss_l1)


#################################################

#   Pose estimation geodesic loss

#################################################

class GeodesicLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, m1, m2):
        with torch.amp.autocast(device_type=m1.device.type, enabled=False):
            m1 = m1.float()
            m2 = m2.float()
            R_diffs = m1 @ m2.permute(0, 2, 1)
            traces = R_diffs.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            cos = torch.clamp((traces - 1.0) / 2.0, -1.0 + self.eps, 1.0 - self.eps)
            radians = torch.acos(cos)
            return radians.mean()



import torch
import torch.nn as nn

class AsymmetricLossOptimized(nn.Module):
    def __init__(self, gamma_neg=3, gamma_pos=0, clip=0.05, eps=1e-8, disable_torch_grad_focal_loss=False, label_smoothing=0.05):
        super(AsymmetricLossOptimized, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps
        self.label_smoothing = label_smoothing

    def forward(self, x, y):
        # 1. SMOOTH LABELS: Strictly for the base Binary Cross Entropy math
        targets_smooth = y * (1 - self.label_smoothing * 2) + self.label_smoothing
        anti_targets_smooth = 1.0 - targets_smooth

        # 2. HARD LABELS: Strictly for routing the Asymmetric Focal weights
        targets_hard = y
        anti_targets_hard = 1.0 - y

        xs_pos = torch.sigmoid(x)
        xs_neg = 1.0 - xs_pos

        # Asymmetric Clipping (only applies to the negative class predictions)
        if self.clip is not None and self.clip > 0:
            xs_neg.add_(self.clip).clamp_(max=1)

        # 3. Base Cross Entropy Loss (Using SMOOTH targets)
        loss = targets_smooth * torch.log(xs_pos.clamp(min=self.eps))
        loss.add_(anti_targets_smooth * torch.log(xs_neg.clamp(min=self.eps)))

        # 4. Asymmetric Focal Scaling (Using HARD targets to maintain exact focal math)
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)
            
            # Isolate p_t using hard 1s and 0s
            pt_pos = xs_pos * targets_hard
            pt_neg = xs_neg * anti_targets_hard
            
            # Calculate (1 - p_t)^gamma
            asymmetric_w = torch.pow(
                1 - pt_pos - pt_neg,
                self.gamma_pos * targets_hard + self.gamma_neg * anti_targets_hard
            )
            
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
                
            loss *= asymmetric_w

        return -loss.sum() / x.size(0)



class WingLoss(nn.Module):
    def __init__(self, w=15.0, epsilon=3.0, image_size = 112):
        super(WingLoss, self).__init__()
        self.w = w
        self.epsilon = epsilon
        self.image_size = image_size
        self.c = self.w - self.w * math.log(1 + self.w / self.epsilon)


    def forward(self, predictions, targets, mask = None):
        
        # scale the coordinates to be between 0 and self.image_size instead of between 0 and 1.
        predictions = predictions * self.image_size
        targets = targets * self.image_size
        
        # predictions and targets should be shape (Batch, 136)
        x = torch.abs(predictions - targets)
        
        # Where error is small (x < w), apply logarithmic loss
        loss1 = self.w * torch.log(1 + x / self.epsilon)
        
        # Where error is large (x >= w), apply linear L1 loss
        loss2 = x - self.c
        
        # Combine them
        loss = torch.where(x < self.w, loss1, loss2)
        
        if mask != None:
            mask_expanded = torch.repeat_interleave(mask, repeats=2, dim=1)
            loss = loss * mask_expanded
        
        return loss.mean()


class SoftWingLoss(nn.Module):
    def __init__(self, w1 = 2, w2 = 15, epsilon=0.5, image_size = 112):
        super(SoftWingLoss, self).__init__()
        self.w1 = w1
        self.w2 = w2
        self.epsilon = epsilon
        self.B = self.w1 - self.w2 * math.log(1 + self.w1 / self.epsilon)
        self.image_size = image_size

    def forward(self, predictions, targets, mask = None):
        
        # scale the coordinates to be between 0 and self.image_size instead of between 0 and 1.
        predictions = predictions * self.image_size
        targets = targets * self.image_size
        
        # predictions and targets should be shape (Batch, 136)
        x = torch.abs(predictions - targets)
        
        # Where error is small (x < w1), apply linear loss
        loss1 = x
        
        # Where error is large (x >= w1), apply logarithmic loss
        loss2 = self.w2 * torch.log(1 + x / self.epsilon) + self.B
        
        # Combine them
        loss = torch.where(x < self.w1, loss1, loss2)
        
        if mask != None:
            mask_expanded = torch.repeat_interleave(mask, repeats=2, dim=1)
            loss = loss * mask_expanded
        
        return loss.mean()


class FocalLoss(nn.Module): # for emotion recognition
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, input, target):
        ce_loss = F.cross_entropy(input, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            focal_loss = self.alpha[target] * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss



###########################

# STAR Loss for landmark detection with heatmaps

############################


import torch.nn.functional as F
from torch.autograd import Variable
###########################
# STAR Loss for landmark detection with heatmaps
###########################

class SmoothL1Distance(nn.Module):
    """
    Element-wise Smooth-L1 distance from Eq. (8) of the STAR Loss paper:
        0.5 / s * x^2   if |x| < s
        |x| - 0.5 * s   otherwise
    """
    def __init__(self, scale: float = 0.01):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        abs_x = torch.abs(x)
        loss = torch.where(
            abs_x < self.scale,
            0.5 / self.scale * (abs_x ** 2),
            abs_x - 0.5 * self.scale
        )
        return loss


class HeatmapSoftWingKLLoss(nn.Module):
    """
    SoftWingLoss on differentiable 2D Soft-Argmax coordinates
    + separable spatial KL(G_gt || softmax(heatmap)) regularization.
    """
    def __init__(
        self,
        image_size: float = 224.0,
        w1: float = 2.0,
        w2: float = 15.0,
        epsilon: float = 0.5,
        sigma_px: float = 2.0,
        kl_weight: float = 0.5,
    ):
        super().__init__()
        self.image_size = float(image_size)
        self.w1 = w1
        self.w2 = w2
        self.epsilon = epsilon
        self.B = self.w1 - self.w2 * math.log(1.0 + self.w1 / self.epsilon)
        self.sigma_norm = sigma_px / self.image_size
        self.kl_weight = kl_weight

    def forward(
        self,
        heatmap_logits: torch.Tensor,
        groundtruth: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        logits = heatmap_logits.float()
        gt = groundtruth.float()
        b, k, h, w = logits.shape
        if gt.dim() == 2:
            gt = gt.view(b, k, 2)  # (B, K, 2) in [0, 1]

        log_prob = F.log_softmax(logits.view(b, k, -1), dim=-1).view(b, k, h, w)
        prob = log_prob.exp()

        # 1. Differentiable Soft-Argmax coordinates in [0, 1]
        xs = (torch.arange(w, device=logits.device, dtype=torch.float32) + 0.5) / w
        ys = (torch.arange(h, device=logits.device, dtype=torch.float32) + 0.5) / h

        pred_x = (prob.sum(dim=2) * xs.view(1, 1, w)).sum(dim=-1)
        pred_y = (prob.sum(dim=3) * ys.view(1, 1, h)).sum(dim=-1)
        pred = torch.stack([pred_x, pred_y], dim=-1)  # (B, K, 2)

        # 2. SoftWing Loss in pixel units [0, image_size]
        abs_err = torch.abs(pred - gt) * self.image_size
        wing = torch.where(
            abs_err < self.w1,
            abs_err,
            self.w2 * torch.log(1.0 + abs_err / self.epsilon) + self.B,
        ).mean(dim=-1)  # (B, K)

        # 3. Separable spatial KL(G_gt || prob) with zero 4D target allocation
        inv_2var = 1.0 / (2.0 * (self.sigma_norm ** 2))
        log_gx = F.log_softmax(-((xs.view(1, 1, w) - gt[..., 0:1]) ** 2) * inv_2var, dim=-1)
        log_gy = F.log_softmax(-((ys.view(1, 1, h) - gt[..., 1:2]) ** 2) * inv_2var, dim=-1)
        gx = log_gx.exp()  # (B, K, W)
        gy = log_gy.exp()  # (B, K, H)

        # H(G_x) + H(G_y) = -E_G[log G], and cross-entropy = -sum_{x,y} G_y(y) log P(y,x) G_x(x)
        neg_entropy = (gx * log_gx).sum(dim=-1) + (gy * log_gy).sum(dim=-1)
        expected_log_prob = (torch.matmul(log_prob, gx.unsqueeze(-1)).squeeze(-1) * gy).sum(dim=-1)
        kl = (neg_entropy - expected_log_prob).clamp(min=0.0)  # (B, K)

        total_per_point = wing + self.kl_weight * kl

        if mask is not None:
            m = (mask > 0).float()
            return (total_per_point * m).sum() / m.sum().clamp(min=1.0)
        return total_per_point.mean()


class FaceParsingLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = 19,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
        label_smoothing: float = 0.02,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        targets = targets.long()

        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=targets.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # 1. Cross-Entropy Loss
        ce_loss = F.cross_entropy(logits, targets, label_smoothing=self.label_smoothing)

        # 2. Multi-Class Soft Dice Loss (averaged over present classes only)
        probs = F.softmax(logits, dim=1)
        targets_one_hot = (
            F.one_hot(targets, num_classes=self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )

        dims = (0, 2, 3)
        intersection = (probs * targets_one_hot).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + targets_one_hot.sum(dim=dims)
        present = targets_one_hot.sum(dim=dims) > 0

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_score[present].mean()

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


class CaptionDistillationLoss(nn.Module):
    def __init__(self, embed_dim=1152, queue_size=4096, temperature=0.07, mode="cosine", fn_threshold = 0.85):
        """
        mode: 'cosine' (simplest) or 'queue_infonce' (contrastive with memory bank)
        """
        super().__init__()
        self.mode = mode
        self.temperature = temperature
        self.queue_size = queue_size
        self.fn_threshold = fn_threshold

        if mode == "queue_infonce":
            queue = F.normalize(torch.randn(queue_size, embed_dim), dim=-1)
            self.register_buffer("queue", queue)
            self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
            self.register_buffer("queue_filled", torch.tensor(False))

    @torch.no_grad()
    def _dequeue_and_enqueue(self, text_embs):
        B = text_embs.shape[0]
        ptr = int(self.queue_ptr)
        if ptr + B <= self.queue_size:
            self.queue[ptr:ptr + B] = text_embs
            if ptr + B == self.queue_size:
                self.queue_filled.fill_(True)
        else:
            first = self.queue_size - ptr
            self.queue[ptr:] = text_embs[:first]
            self.queue[:B - first] = text_embs[first:]
            self.queue_filled.fill_(True)
        self.queue_ptr[0] = (ptr + B) % self.queue_size

    def forward(self, pred_visual, target_text):
        if pred_visual.shape[0] == 0:
            return pred_visual.sum() * 0.0

        v = F.normalize(pred_visual.float(), dim=-1)
        t = F.normalize(target_text.detach().float(), dim=-1)

        if self.mode == "cosine":
            return (1.0 - (v * t).sum(dim=-1)).mean()

        ptr = int(self.queue_ptr)
        active_queue = self.queue if self.queue_filled else self.queue[:ptr]

        if active_queue.shape[0] == 0:
            loss = (1.0 - (v * t).sum(dim=-1)).mean()
        else:
            pos_logits = (v * t).sum(dim=-1, keepdim=True)         # (B_c, 1)
            neg_logits = torch.matmul(v, active_queue.T)           # (B_c, K_active)
            text_sim = torch.matmul(t, active_queue.T)
            neg_logits = neg_logits.masked_fill(text_sim > self.fn_threshold, float("-inf"))

            logits = torch.cat([pos_logits, neg_logits], dim=1) / self.temperature
            labels = torch.zeros(v.shape[0], dtype=torch.long, device=v.device)
            loss = F.cross_entropy(logits, labels)

        if self.training:
            self._dequeue_and_enqueue(t)
        return loss
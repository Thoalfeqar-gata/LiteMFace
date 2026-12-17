import numpy as np
import torch
import torch.nn as nn

"""

    Weighting by learning speed.

"""

class DynamicWeightAverage:
    def __init__(self, num_tasks, Temperature = 1.0):
        self.num_tasks = num_tasks
        self.T = Temperature
        # Store the average loss of each task from the previous epoch
        self.avg_losses_previous_epoch = None

    def get_weights(self, avg_losses_current_epoch):
        """
            Calculates the dynamic weights for each task based on the current and previous epoch's average losses.
            Args:
                avg_losses_current_epoch: A numpy array of the average loss for each task in the current epoch.
            Returns:
                weights: A numpy array of weights for each task.
        """
        if avg_losses_current_epoch is None:
            return np.ones(self.num_tasks, dtype=np.float32)

        # On the first epoch, use equal weights and store the current losses for the next epoch.
        if self.avg_losses_previous_epoch is None:
            weights = np.ones(self.num_tasks, dtype=np.float32)
            self.avg_losses_previous_epoch = avg_losses_current_epoch.copy()
            return weights
        
        else:
            W = np.zeros(self.num_tasks, dtype=np.float32)
            W = np.divide(avg_losses_current_epoch, self.avg_losses_previous_epoch + 1e-8)
            weights = np.exp(W / self.T)
            weights = weights / np.sum(weights)
            weights *= self.num_tasks

            self.avg_losses_previous_epoch = avg_losses_current_epoch.copy()

            return weights



class UncertaintyLoss(nn.Module):
    def __init__(self, num_tasks=11, max_log_var=3):
        super(UncertaintyLoss, self).__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        self.max_log_var = max_log_var

    def _bounded_log_vars(self):
        bounded = self.max_log_var * torch.tanh(self.log_vars / self.max_log_var)
        # Prevent task 0 (Face Recognition) weight exp(-s_0) from dropping below 1.0
        bounded = torch.cat([bounded[:1].clamp(max=0.0), bounded[1:]], dim=0)
        return bounded
    
    def forward(self, losses, valid_mask=None):
        total_loss = 0
        bounded_log_vars = self._bounded_log_vars()

        for i, raw_loss in enumerate(losses):
            if valid_mask is not None and not valid_mask[i]:
                continue
            precision = torch.exp(-bounded_log_vars[i])
            total_loss += precision * raw_loss + bounded_log_vars[i]

        return total_loss

    def get_weights(self):
        return torch.exp(-self._bounded_log_vars()).detach().cpu().numpy()
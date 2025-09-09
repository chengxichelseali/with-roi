import torch
import torch.nn.functional as F

def zncc_loss(I_pred, I_actual, eps=1e-8):

    mean_pred = torch.mean(I_pred, dim=[2, 3], keepdim=True)
    mean_actual = torch.mean(I_actual, dim=[2, 3], keepdim=True)

    std_pred = torch.std(I_pred, dim=[2, 3], keepdim=True) + eps
    std_actual = torch.std(I_actual, dim=[2, 3], keepdim=True) + eps

    zncc_map = ((I_pred - mean_pred) * (I_actual - mean_actual)) / (std_pred * std_actual)
    zncc_score = torch.mean(zncc_map, dim=[2, 3])

    loss = 1 - zncc_score.mean()
    return loss

def compute_main_loss(I_pred, I_actual):

    return zncc_loss(I_pred, I_actual)

def compute_warmup_loss(I_pred, I_actual):

    residual = (I_actual - I_pred) ** 2
    loss = torch.log10(1 + residual)
    return loss.mean()



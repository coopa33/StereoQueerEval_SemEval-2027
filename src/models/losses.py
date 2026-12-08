import torch
import torch.nn.functional as F
from globals import (
    DB_ALPHA,
    DB_BETA,
    DB_FOCAL_ALPHA,
    DB_FOCAL_GAMMA,
    DB_KAPPA,
    DB_LAMBDA,
    DB_MU,
    DB_NOFOCAL_WEIGHT,
)


def db_loss(labels, logits, freq, train_num, focal=False):

    # An identity without training examples counts as 1: the loss is undefined for 0 (NaN for every example)
    freq = torch.as_tensor(freq, dtype=torch.float32, device=logits.device).clamp(min=1)
    # Re-balanced weight: (1/n_i) / sum of 1/n_j over the identities of the example, smoothed
    freq_inv = 1 / freq
    r = freq_inv / (labels * freq_inv).sum(1, keepdim=True)
    weight = torch.sigmoid(DB_BETA * (r - DB_MU)) + DB_ALPHA
    
    # Negative-tolerant regularization: class-specific bias, then negatives' logits * lambda, weight / lambda
    logits = logits - DB_KAPPA * torch.log(train_num / freq - 1)
    logits = logits * (1 - labels) * DB_LAMBDA + logits * labels
    weight = weight / DB_LAMBDA * (1 - labels) + weight * labels

    if not focal:
        return DB_NOFOCAL_WEIGHT * F.binary_cross_entropy_with_logits(logits, labels, weight=weight)
    
    pt = torch.exp(-F.binary_cross_entropy_with_logits(logits, labels, reduction="none"))
    alpha_t = torch.where(labels == 1, DB_FOCAL_ALPHA, 1 - DB_FOCAL_ALPHA)
    bce = F.binary_cross_entropy_with_logits(logits, labels, weight=weight, reduction="none")
    return (alpha_t * (1 - pt) ** DB_FOCAL_GAMMA * bce).mean()
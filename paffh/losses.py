import torch
import torch.nn as nn
import torch.nn.functional as F


class TMSE(nn.Module):
    """
    Temporal MSE Loss Function
    Proposed in Y. A. Farha et al. MS-TCN: Multi-Stage Temporal Convolutional Network for ActionSegmentation in CVPR2019
    arXiv: https://arxiv.org/pdf/1903.01945.pdf
    """
    def __init__(self, threshold: float = 4, ignore_index: int = 255) -> None:
        super().__init__()
        self.threshold = threshold
        self.ignore_index = ignore_index
        self.mse = nn.MSELoss(reduction="none")

    def forward(self, preds: torch.Tensor, gts: torch.Tensor) -> torch.Tensor:
        total_loss = 0.0
        batch_size = preds.shape[0]
        for pred, gt in zip(preds, gts):
            pred = pred[:, torch.where(gt != self.ignore_index)[0]]
            loss = self.mse(F.log_softmax(pred[:, 1:], dim=1), F.log_softmax(pred[:, :-1], dim=1))
            loss = torch.clamp(loss, min=0, max=self.threshold**2)
            total_loss += torch.mean(loss)
        return total_loss / batch_size


class GaussianSimilarityTMSE(nn.Module):
    """
    Temporal MSE Loss Function with Gaussian Similarity Weighting
    """
    def __init__(self, threshold: float = 4, sigma: float = 1.0, ignore_index: int = 255) -> None:
        super().__init__()
        self.threshold = threshold
        self.ignore_index = ignore_index
        self.mse = nn.MSELoss(reduction="none")
        self.sigma = sigma

    def forward(self, preds: torch.Tensor, gts: torch.Tensor, sim_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            preds: the output of model before softmax. (N, C, T)
            gts: Ground Truth. (N, T)
            sim_index: similarity index. (N, C, T)
        Return:
            the value of Temporal MSE weighted by Gaussian Similarity.
        """
        total_loss = 0.0
        batch_size = preds.shape[0]
        if sim_index.dim() == 4:
            b, c, v, t = sim_index.size()
            sim_index = sim_index.reshape(b, c * v, t)
        elif sim_index.dim() == 3:
            pass
        else:

            raise ValueError("Expected a 3D or 4D similarity tensor")
        for pred, gt, sim in zip(preds, gts, sim_index):
            pred = pred[:, torch.where(gt != self.ignore_index)[0]]
            sim = sim[:, torch.where(gt != self.ignore_index)[0]]
            diff = sim[:, 1:] - sim[:, :-1]
            similarity = torch.exp(-torch.norm(diff, dim=0) / (2 * self.sigma**2))
            loss = self.mse(F.log_softmax(pred[:, 1:], dim=1), F.log_softmax(pred[:, :-1], dim=1))
            loss = torch.clamp(loss, min=0, max=self.threshold**2)
            loss = similarity * loss
            total_loss += torch.mean(loss)
        return total_loss / batch_size


def unified_decoupled_proto_loss(sh_rgb, sh_skel, pr_rgb, pr_skel, prototypes, target, mask,
                                 temperature=0.1):
    def get_dec_loss_tensor(f_s, f_p):
        v1 = F.normalize(f_s, p=2, dim=1)
        v2 = F.normalize(f_p, p=2, dim=1)
        return torch.abs(torch.sum(v1 * v2, dim=1, keepdim=True))

    loss_dec = (get_dec_loss_tensor(sh_rgb, pr_rgb) + get_dec_loss_tensor(sh_skel, pr_skel))
    loss_dec = (loss_dec * mask).sum() / (mask.sum() + 1e-6)
    K = prototypes.shape[0]
    p_norm = F.normalize(prototypes, p=2, dim=1)
    sim_rgb = torch.einsum('bct,kc->bkt', F.normalize(sh_rgb, p=2, dim=1), p_norm) / temperature
    sim_skel = torch.einsum('bct,kc->bkt', F.normalize(sh_skel, p=2, dim=1), p_norm) / temperature
    safe_target = target.clone()
    is_ignore = (target == 255)
    safe_target[is_ignore] = 0
    target_oh = F.one_hot(safe_target, num_classes=K).permute(0, 2, 1).float()
    target_oh.masked_fill_(is_ignore.unsqueeze(1), 0.0)

    def hard_ce_equivalent(logits, gt, oh_mask, ignore_mask, k=3):
        base_ce = F.cross_entropy(logits, gt, ignore_index=255, reduction='none')
        neg_logits = logits.clone()
        neg_logits.masked_fill_(oh_mask.bool(), -1e9)
        neg_logits.masked_fill_(ignore_mask.unsqueeze(1), -1e9)
        actual_k = min(k, K - 1)
        hard_neg, _ = torch.topk(neg_logits, k=actual_k, dim=1)
        penalty = torch.logsumexp(hard_neg, dim=1)
        penalty = penalty.masked_fill(ignore_mask, 0.0)
        return base_ce + 0.1 * penalty

    loss_proto = (hard_ce_equivalent(sim_rgb, target, target_oh, is_ignore) +
                  hard_ce_equivalent(sim_skel, target, target_oh, is_ignore))
    return 0.01 * loss_dec + 0.1 * (loss_proto * mask.squeeze(1)).sum() / (mask.sum() * 2 + 1e-6)


def segment_video_labels(video_labels_batch):
    """Keep the reference contrastive pooling convention at transitions to padding."""
    segments_batch = []
    for video_labels in video_labels_batch:
        segments = []
        current_label = None
        segment_start = 0
        for i, label in enumerate(video_labels):
            label = label.item()
            if label != current_label:
                if (current_label is not None) and (label != 255):
                    segment_length = i - segment_start
                    segments.append((current_label, segment_length, segment_start, i - 1))
                current_label = label
                segment_start = i
        if (current_label is not None) and (video_labels[-1] != 255):
            segment_length = len(video_labels) - segment_start
            segments.append((current_label, segment_length, segment_start, len(video_labels) - 1))
        segments_batch.append(segments)
    return segments_batch


def generate_segment_features(output_feature, t_segment, device):
    segment_features = []
    for i in range(len(t_segment)):
        segment_list = t_segment[i]
        for j in range(len(segment_list)):
            start_frame = segment_list[j][2]
            end_frame = segment_list[j][3] + 1
            segment_feature = output_feature[i, :, start_frame:end_frame].mean(dim=-1)
            segment_features.append(segment_feature)
    segment_features = torch.stack(segment_features).to(device)
    return segment_features


def create_logits(x1, x2, logit_scale):
    x1 = x1 / x1.norm(dim=-1, keepdim=True)
    x2 = x2 / x2.norm(dim=-1, keepdim=True)
    logits_per_x1 = logit_scale * x1 @ x2.t()
    logits_per_x2 = logit_scale * x2 @ x1.t()
    return logits_per_x1, logits_per_x2


class ActionSegmentationLoss(nn.Module):
    def __init__(self, tmse, gstmse, tmse_weight, gstmse_weight):
        super().__init__()
        self.tmse = TMSE() if tmse else None
        self.gstmse = GaussianSimilarityTMSE() if gstmse else None
        self.tmse_weight = tmse_weight
        self.gstmse_weight = gstmse_weight

    def forward(self, logits, labels, skeleton):
        loss = F.cross_entropy(logits, labels, ignore_index=255)
        if self.tmse is not None:
            loss = loss + self.tmse_weight * self.tmse(logits, labels)
        if self.gstmse is not None:
            loss = loss + self.gstmse_weight * self.gstmse(logits, labels, skeleton)
        return loss


class BoundaryRegressionLoss(nn.Module):
    def __init__(self, pos_weight):
        super().__init__()
        self.boundary_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, target, mask):
        return sum(self.boundary_bce(pred[m], gt[m])
                   for pred, gt, m in zip(logits, target, mask)) / len(target)


class KLLoss(nn.Module):
    def forward(self, logits, ground_truth):
        target = F.softmax(ground_truth * 10, dim=1)
        return F.kl_div(F.log_softmax(logits, dim=1), target, reduction="none").mean() * logits.shape[0]

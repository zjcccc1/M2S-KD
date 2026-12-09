"""Feature alignment and cross-head losses used by M2S-KD."""

import torch
import torch.nn.functional as F


def _gather_locations(feature, index, index_all=None):
    # Flatten the spatial grid and gather each output channel at its indices.
    flattened = feature.flatten(start_dim=2).transpose(1, 2)
    if index_all is None:
        index_all = index[:, :, None].expand(-1, -1, flattened.shape[-1])
    return flattened.gather(1, index_all)


def align_scale(student_feature, teacher_feature):
    batch, channels, height, width = student_feature.size()
    student_flat = student_feature.permute(1, 0, 2, 3).reshape(channels, -1)
    teacher_flat = teacher_feature.detach().permute(
        1, 0, 2, 3).reshape(channels, -1)

    student_mean = student_flat.mean(dim=-1, keepdim=True)
    student_std = student_flat.std(dim=-1, keepdim=True)
    teacher_mean = teacher_flat.mean(dim=-1, keepdim=True)
    teacher_std = teacher_flat.std(dim=-1, keepdim=True)

    aligned = (student_flat - student_mean) / (student_std + 1e-6)
    aligned = aligned * teacher_std + teacher_mean
    return aligned.reshape(channels, batch, height, width).permute(1, 0, 2, 3)


def quality_focal_kd_loss(prediction, teacher_prediction, beta):
    target = teacher_prediction.detach().sigmoid()
    loss = F.binary_cross_entropy_with_logits(
        prediction, target, reduction='none')
    focal_weight = torch.abs(prediction.sigmoid() - target).pow(beta)
    return (loss * focal_weight).mean()


def regression_kd_loss(prediction, teacher_prediction, mask, index,
                       confidence, index_all=None):
    prediction = _gather_locations(
        prediction, index, index_all=index_all)
    target = _gather_locations(
        teacher_prediction.detach(), index, index_all=index_all)

    weight = mask.unsqueeze(2).expand_as(prediction).float()
    weight = weight * confidence.expand_as(prediction)
    loss = F.l1_loss(prediction, target, reduction='none') * weight
    return loss.sum() / (weight.sum() + 1e-4)


def cross_head_distillation(
        student_features, teacher_features, teacher_head, teacher_prediction,
        mask, index, index_all, beta=1.0):
    """Return the hm, mov and wh losses before branch weighting.

    Use an evaluation-mode teacher head with its parameters frozen. Compute
    teacher_features and teacher_prediction on multi-window inputs, and
    student_features on single-window inputs. Keep autograd enabled for this
    call so that the cross-head losses update the student features.
    """
    aligned_features = [
        align_scale(student, teacher)
        for student, teacher in zip(student_features, teacher_features)
    ]
    cross_prediction = teacher_head(aligned_features)

    teacher_confidence = _gather_locations(
        teacher_prediction["hm"].detach().sigmoid(), index)
    teacher_confidence = teacher_confidence.max(dim=2, keepdim=True).values
    return {
        "hm": quality_focal_kd_loss(
            cross_prediction["hm"], teacher_prediction["hm"], beta),
        "mov": regression_kd_loss(
            cross_prediction["mov"], teacher_prediction["mov"], mask,
            index, teacher_confidence),
        "wh": regression_kd_loss(
            cross_prediction["wh"], teacher_prediction["wh"], mask,
            index, teacher_confidence, index_all=index_all),
    }

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional
import numpy as np
from scipy.spatial import distance, cKDTree

from ._functional import label_smoothed_nll_loss


def loss_Rotation(pred_R, gt_R, label, model):
    """
    :param pred_R: a tensor [N, 3, 3]
    :param gt_R: a tensor [N, 3, 3]
    :param label: a tensor [N, ]
    :param model: a tensor [N_cls, 1024, 3]
    :return:
    """
    device = pred_R.device
    models_pcd = model[label - 1].to(device)
    gt_points = models_pcd.float() @ gt_R
    pred_points = models_pcd.float() @ pred_R
    loss = ((pred_points - gt_points) ** 2).sum(dim=2).sqrt().mean()
    return loss


def adds_loss(pred_R, gt_R, label, model):
    device = pred_R.device
    models_pcd = model[label - 1].to(device)
    gt_points = models_pcd.float() @ gt_R
    pred_points = models_pcd.float() @ pred_R

    pred_points = pred_points.unsqueeze(1).expand(-1, gt_points.size(1), -1, -1)
    gt_points = gt_points.unsqueeze(2).expand(-1, -1, pred_points.size(2), -1)

    dist_mat = torch.sqrt(((pred_points - gt_points) ** 2).sum(dim=3))
    min_dist, _ = torch.min(dist_mat, dim=1)

    return torch.mean(min_dist)


###-------*********----------###
def loss_Rotation_with_cylindrical_symmetry(pred_R, gt_R, label, model, symmetric_object=True):
    """
    :param pred_R: a tensor [N, 3, 3]
    :param gt_R: a tensor [N, 3, 3]
    :param label: a tensor [N, ]
    :param model: a tensor [N_cls, 1024, 3]
    :param symmetric_object: a boolean indicating whether the object is symmetric
    :return:
    """
    device = pred_R.device
    models_pcd = model[label - 1].to(device)
    # models_pcd = model[0].to(device)
    gt_points = models_pcd.float() @ gt_R
    pred_points = models_pcd.float() @ pred_R

    # 计算旋转损失
    rotation_loss = ((pred_points - gt_points) ** 2).sum(dim=2).sqrt().mean()

    # 对称性损失
    if symmetric_object:
        mirrored_pred_R = mirror_rotation(pred_R)
        mirrored_pred_points = models_pcd.float() @ mirrored_pred_R
        symmetry_loss = F.mse_loss(mirrored_pred_points, pred_points)
        total_loss = rotation_loss + symmetry_loss
    else:
        total_loss = rotation_loss

    return total_loss


def mirror_rotation(rotation_matrix):
    # 镜像操作：将旋转矩阵关于Z轴进行对称
    mirrored_rotation_matrix = rotation_matrix.clone()
    mirrored_rotation_matrix[:, :, [0, 1]] = -mirrored_rotation_matrix[:, :, [0, 1]]
    return mirrored_rotation_matrix


# def loss_rotation_ignore_z(pred_R, gt_R):
#     """
#     忽略z轴的旋转
#     :param pred_R: shape (N, cls, 3, 3)
#     :param gt_R: shape (N, cls, 3, 3)
#     :return: z轴夹角
#     """
#     fixed_axis = torch.tensor([0, 0, 1]).float().to(pred_R.device)
#     fixed_axis = fixed_axis.unsqueeze(0).unsqueeze(0)
#
#     r1_proj = torch.matmul(pred_R, fixed_axis.transpose(-2, -1))
#     r2_proj = torch.matmul(gt_R, fixed_axis.transpose(-2, -1))
#
#     r1_proj = r1_proj.squeeze(-1)
#     r2_proj = r2_proj.squeeze(-1)
#
#     dot_product = torch.einsum('ijk,ijk->ij', [r1_proj, r2_proj])
#     norm_product = torch.norm(r1_proj, dim=2) * torch.norm(r2_proj, dim=2)
#     cos_theta = dot_product / norm_product.clamp(min=1e-12)
#
#     # cos_theta = (torch.bmm(r1_proj, r2_proj) /
#     #              (torch.norm(r1_proj, dim=1, keepdim=True) * torch.norm(r2_proj, dim=1, keepdim=True)).clamp(min=1e-12))
#     cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
#
#     theta = torch.acos(cos_theta)
#     # theta = torch.rad2deg(theta)
#
#     loss = torch.mean(theta)
#
#     return loss


def loss_rotation_ignore_z(pred_R, gt_R):
    """
    忽略z轴的旋转
    :param pred_R: shape (N, 3, 3)
    :param gt_R: shape (N, 3, 3)
    :return: z轴夹角
    """
    fixed_axis = torch.tensor([0, 0, 1]).float().to(pred_R.device)
    fixed_axis = fixed_axis.unsqueeze(0)

    r1_proj = torch.matmul(pred_R, fixed_axis.transpose(-2, -1))
    r2_proj = torch.matmul(gt_R, fixed_axis.transpose(-2, -1))

    r1_proj = r1_proj.squeeze(-1)
    r2_proj = r2_proj.squeeze(-1)

    # dot_product = torch.einsum('ik,ik->i', [r1_proj, r2_proj])
    # norm_product = torch.norm(r1_proj, dim=1) * torch.norm(r2_proj, dim=1)
    # cos_theta = dot_product / norm_product.clamp(min=1e-12)
    #
    # cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
    #
    # theta = torch.acos(cos_theta)
    # theta = torch.rad2deg(theta)
    # loss = torch.mean(theta)

    r1_proj_norm = r1_proj / torch.norm(r1_proj, dim=1, keepdim=True).clamp(min=1e-12)
    r2_proj_norm = r2_proj / torch.norm(r2_proj, dim=1, keepdim=True).clamp(min=1e-12)

    diff = r1_proj_norm - r2_proj_norm
    loss = torch.norm(diff, dim=1).mean()

    return loss


class QuaternionLoss(nn.Module):
    def __init__(self):
        super(QuaternionLoss, self).__init__()

    def forward(self, pred_quat, true_quat):
        pred_quat = F.normalize(pred_quat, dim=-1)
        loss = 1 - torch.pow(torch.abs(torch.sum(pred_quat * true_quat, dim=2)), 2)
        return loss.mean()
###-------*********----------###


class SymmetricLoss(nn.Module):
    def __init__(self):
        super(SymmetricLoss, self).__init__()

    def forward(self, pred_rot, true_rot):

        cos_angle = (torch.einsum('bii->b', torch.bmm(pred_rot.transpose(1, 2), true_rot)) - 1) / 2
        cos_angle = torch.clamp(cos_angle, -1.0 + 1e-7, 1.0 - 1e-7)
        angle_diff = torch.acos(cos_angle)

        symmertric_dist = torch.min(angle_diff, 2 * torch.pi - angle_diff)

        return symmertric_dist.mean()


class SymmetricLoss_Batch(nn.Module):
    def __init__(self):
        super(SymmetricLoss_Batch, self).__init__()

    def forward(self, pred_rot, true_rot):

        cos_angle = (torch.einsum('bcii->bc', torch.matmul(pred_rot.transpose(-1, -2), true_rot)) - 1) / 2
        cos_angle = torch.clamp(cos_angle, -1.0 + 1e-7, 1.0 - 1e-7)
        angle_diff = torch.acos(cos_angle)

        symmertric_dist = torch.min(angle_diff, 2 * torch.pi - angle_diff)

        return symmertric_dist.mean()


def shape_loss_Rotation(pred_R, gt_R, label, model):

    device = pred_R.device
    models_pcd = model[label - 1].to(device)

    # num_points = models_pcd.shape[0]

    pred_points = models_pcd.float() @ pred_R
    gt_points = models_pcd.float() @ gt_R

    cls = gt_R.shape[0]
    losses = 0
    for c in range(cls):
        tree = cKDTree(gt_points[c].detach().cpu().numpy())
        distance, indices = tree.query(pred_points[c].detach().cpu().numpy())
        closest_points = gt_points[c][indices]
        closest_points = closest_points.to(device)
        loss = torch.mean(torch.linalg.norm(pred_points[c] - closest_points, dim=-1))
        losses += loss

    return losses


def loss_cross_entropy(scores, labels):
    """
    scores: a tensor [batch_size, num_classes, height, width]
    labels: a tensor [batch_size, num_classes, height, width]
    """

    cross_entropy = -torch.sum(labels * torch.log(scores + 1e-10), dim=1)
    loss = torch.div(torch.sum(cross_entropy), torch.sum(labels)+1e-10)

    return loss


class SoftCrossEntropyLoss(nn.Module):
    __constants__ = ["reduction", "ignore_index", "smooth_factor"]

    def __init__(
            self,
            reduction: str = "mean",
            smooth_factor: Optional[float] = None,
            ignore_index: Optional[int] = -100,
            dim: int = 1,
    ):
        """Drop-in replacement for torch.nn.CrossEntropyLoss with label_smoothing

        Args:
            smooth_factor: Factor to smooth target (e.g. if smooth_factor=0.1 then [1, 0, 0] -> [0.9, 0.05, 0.05])

        Shape
             - **y_pred** - torch.Tensor of shape (N, C, H, W)
             - **y_true** - torch.Tensor of shape (N, H, W)

        Reference
            https://github.com/BloodAxe/pytorch-toolbelt
        """
        super().__init__()
        self.smooth_factor = smooth_factor
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.dim = dim

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        log_prob = F.log_softmax(y_pred, dim=self.dim)
        return label_smoothed_nll_loss(
            log_prob,
            y_true,
            epsilon=self.smooth_factor,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            dim=self.dim,
        )

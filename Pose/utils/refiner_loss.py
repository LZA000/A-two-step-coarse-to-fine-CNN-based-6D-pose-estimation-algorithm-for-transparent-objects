import torch
import torch.nn as nn


class ReprojectionLoss(nn.Module):
    def __init__(self):
        super(ReprojectionLoss, self).__init__()

    def forward(self, K, R_est, t_est, R_gt, t_gt, pts):
        # pts = torch.tensor(pts)
        # pts = pts.float()
        # K = torch.tensor(K).to('cuda')
        #
        # pts_est = self.transform_pts_Rt(pts, R_est, t_est)
        # pts_gt = self.transform_pts_Rt(pts, R_gt, t_gt)
        #
        # pixels_est = torch.matmul(K, pts_est.t()).t()
        # pixels_gt = torch.matmul(K, pts_gt.t()).t()
        #
        # est = torch.zeros_like(pixels_est)
        # gt = torch.zeros_like(pixels_gt)
        #
        # est[:, 0] = pixels_est[:, 0] / pixels_est[:, 2]
        # est[:, 1] = pixels_est[:, 1] / pixels_est[:, 2]
        #
        # gt[:, 0] = pixels_gt[:, 0] / pixels_gt[:, 2]
        # gt[:, 1] = pixels_gt[:, 1] / pixels_gt[:, 2]
        #
        # e = torch.norm(est - gt, dim=1).mean()

        pts = pts.float()
        K = torch.from_numpy(K).float().to(t_gt.device)

        pts_est = self.transform_pts_Rt(pts, R_est, t_est)
        pts_gt = self.transform_pts_Rt(pts, R_gt, t_gt)

        pixels_est = torch.mm(K, pts_est.t())
        pixels_est = pixels_est.t()
        pixels_gt = torch.mm(K, pts_gt.t())
        pixels_gt = pixels_gt.t()

        n = pts.shape[0]
        est = torch.zeros((n, 2), dtype=torch.float32)
        est[:, 0] = torch.div(pixels_est[:, 0], pixels_est[:, 2])
        est[:, 1] = torch.div(pixels_est[:, 1], pixels_est[:, 2])

        gt = torch.zeros((n, 2), dtype=torch.float32)
        gt[:, 0] = torch.div(pixels_gt[:, 0], pixels_gt[:, 2])
        gt[:, 1] = torch.div(pixels_gt[:, 1], pixels_gt[:, 2])

        e = torch.norm(est - gt, dim=1).mean()

        return e

    def transform_pts_Rt(self, pts, R, t):
        # pts_t = torch.matmul(R, pts.t()) + t.reshape((3, 1))
        # return pts_t
        pts_t = torch.mm(R, pts.t()) + t.reshape((3, 1))
        return pts_t.t()


def MatchingLoss(R_est, t_est, R_gt, t_gt, pts):
    pts = pts.float()

    pts_est = transform_pts_Rt(pts, R_est, t_est)
    pts_gt = transform_pts_Rt(pts, R_gt, t_gt)

    l1_distance = torch.sum(torch.abs(pts_est - pts_gt), dim=1)
    ave_l1_distance = torch.mean(l1_distance)
    return ave_l1_distance


def transform_pts_Rt(pts, R, t):
    pts_t = torch.mm(R, pts.t()) + t.reshape((3, 1))
    return pts_t.t()


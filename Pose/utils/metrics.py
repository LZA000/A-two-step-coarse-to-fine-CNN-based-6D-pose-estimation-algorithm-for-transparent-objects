import numpy as np
from scipy import spatial
from scipy.spatial import distance
from scipy.spatial.transform import Rotation
import math
import torch


###### 评价指标  -语义分割(IoU)，-6D位姿估计(ADD, ADD-S) #######
def fast_iou(pred, label, num_classes):
    y_true = np.reshape(label, [-1]).astype(np.int64)
    y_pred = np.reshape(pred, [-1])

    conf_matrix = np.zeros((num_classes, num_classes))
    for t, p in zip(y_true, y_pred):
        conf_matrix[t, p] += 1

    intersection = np.diag(conf_matrix)
    ground_truth_set = conf_matrix.sum(axis=1)
    predicted_set = conf_matrix.sum(axis=0)
    union = ground_truth_set + predicted_set - intersection

    IoU = intersection / (union + 1e-6).astype(np.float32)
    return IoU


def transform_pts_Rt(pts, R, t):
    assert (pts.shape[1] == 3)
    pts_t = R.dot(pts.T) + t.reshape((3, 1))
    return pts_t.T


def add(R_est, t_est, R_gt, t_gt, pts):
    pts_est = transform_pts_Rt(pts, R_est, t_est)
    pts_gt = transform_pts_Rt(pts, R_gt, t_gt)
    e = np.linalg.norm(pts_est - pts_gt, axis=1).mean()
    return e


def adi(R_est, t_est, R_gt, t_gt, pts):
    pts_est = transform_pts_Rt(pts, R_est, t_est)
    pts_gt = transform_pts_Rt(pts, R_gt, t_gt)

    nn_index = spatial.cKDTree(pts_est)
    nn_dists, _ = nn_index.query(pts_gt, k=1)

    e = nn_dists.mean()
    return e


def compute_model_diameter(model_points):
    cls = model_points.shape[0]
    diameter = np.zeros((cls, 1))
    for c in range(cls):
        distances = distance.pdist(model_points[c])
        diameter[c] = np.max(distances)
    return diameter


def compute_accuracy(adds, threshold):
    num_correct = (adds < threshold).sum()
    accuracy = num_correct / len(adds)
    return accuracy
    # return num_correct


def count_num(adds, threshold):
    num_correct = (adds < threshold).sum()
    return num_correct


def compute_5cm5o(t, r, threshold):
    num_correct = ((t < threshold*0.01) & (r < threshold)).sum()
    accuracy = num_correct / len(t)
    return accuracy
    # return num_correct


def reproj(K, R_est, t_est, R_gt, t_gt, pts):
    """
    重投影误差
    :param K: 相机内参
    :param R_est:
    :param t_est:
    :param R_gt:
    :param t_gt:
    :param pts:
    :return:
    """
    pts_est = transform_pts_Rt(pts, R_est, t_est)
    pts_gt = transform_pts_Rt(pts, R_gt, t_gt)

    pixels_est = K.dot(pts_est.T)
    pixels_est = pixels_est.T
    pixels_gt = K.dot(pts_gt.T)
    pixels_gt = pixels_gt.T

    n = pts.shape[0]
    est = np.zeros((n, 2), dtype=np.float32)
    est[:, 0] = np.divide(pixels_est[:, 0], pixels_est[:, 2])
    est[:, 1] = np.divide(pixels_est[:, 1], pixels_est[:, 2])

    gt = np.zeros((n, 2), dtype=np.float32)
    gt[:, 0] = np.divide(pixels_gt[:, 0], pixels_gt[:, 2])
    gt[:, 1] = np.divide(pixels_gt[:, 1], pixels_gt[:, 2])

    e = np.linalg.norm(est - gt, axis=1).mean()
    return e


def re(R_est, R_gt):
    assert (R_est.shape == R_gt.shape == (3, 3))
    error_cos = 0.5 * (np.trace(R_est.dot(np.linalg.inv(R_gt))) - 1.0)
    error_cos = min(1.0, max(-1.0, error_cos))
    error = math.acos(error_cos)
    error = 180.0 * error / np.pi
    return error


# def re_ignore_z(R_est, R_gt):
#     assert (R_est.shape == R_gt.shape == (3, 3))
#     r1 = Rotation.from_matrix(R_est)
#     r2 = Rotation.from_matrix(R_gt)
#
#     fixed_axis = [0, 0, 1]
#
#     r1_proj = r1.apply(fixed_axis)
#     r2_proj = r2.apply(fixed_axis)
#
#     delta_rot = Rotation.align_vectors(r1_proj[None, :], r2_proj[None, :])[0]
#
#     angle = delta_rot.magnitude()
#
#
#     return angle


def re_ignore_z(R_est, R_gt):
    # 忽略z轴的旋转
    fixed_axis = np.array([0, 0, 1], dtype=np.float32)
    fixed_axis = fixed_axis[np.newaxis, :]

    r1_proj = np.matmul(R_est, fixed_axis.T)
    r2_proj = np.matmul(R_gt, fixed_axis.T)

    cos_theta = np.dot(r1_proj.squeeze(), r2_proj.squeeze()) / (np.linalg.norm(r1_proj) * np.linalg.norm(r2_proj))
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    theta = np.arccos(cos_theta)
    theta = np.degrees(theta)

    return theta


def te(t_est, t_gt):
    # assert (t_est.shape == t_gt.shape == 3)
    error = np.linalg.norm(t_gt - t_est)
    # t_gt = torch.tensor(t_gt)
    # t_est = torch.tensor(t_est)
    # error = torch.nn.functional.l1_loss(t_gt, t_est)
    return error


####### ------                            ------######

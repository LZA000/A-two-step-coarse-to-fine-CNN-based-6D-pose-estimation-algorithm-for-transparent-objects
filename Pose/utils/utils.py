import OpenEXR
import Imath
import numpy as np
import cv2
import pyrender
import trimesh
import os
from pyquaternion import Quaternion

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou
from torchvision.utils import make_grid
from scipy.spatial.transform import Rotation as R


def conjugate_quaternion(quaternion):
    quaternion = Quaternion(quaternion[0], quaternion[1], quaternion[2], quaternion[3])
    con_quat = quaternion.conjugate
    return con_quat


# def quaternion_to_matrix(quaternion):
#     # from_quat()输入四元素格式为(x,y,z,w)
#     r = R.from_quat(quaternion)
#     return r.as_matrix()


def euler_to_matrix(euler):
    r = R.from_euler('xyz', euler)
    rotation_matrix = r.as_matrix()
    return rotation_matrix


def exr_loader(EXR_PATH, ndim=3):
    """Loads a .exr file as a numpy array

    Args:
        EXR_PATH: path to the exr file
        ndim: number of channels that should be in returned array. Valid values are 1 and 3.
                        if ndim=1, only the 'R' channel is taken from exr file
                        if ndim=3, the 'R', 'G' and 'B' channels are taken from exr file.
                            The exr file must have 3 channels in this case.
    Returns:
        numpy.ndarray (dtype=np.float32): If ndim=1, shape is (height x width)
                                          If ndim=3, shape is (3 x height x width)

    """

    exr_file = OpenEXR.InputFile(EXR_PATH)
    cm_dw = exr_file.header()['dataWindow']
    size = (cm_dw.max.x - cm_dw.min.x + 1, cm_dw.max.y - cm_dw.min.y + 1)

    pt = Imath.PixelType(Imath.PixelType.FLOAT)

    if ndim == 3:
        # read channels indivudally
        allchannels = []
        for c in ['R', 'G', 'B']:
            # transform data to numpy
            channel = np.frombuffer(exr_file.channel(c, pt), dtype=np.float32)
            channel.shape = (size[1], size[0])
            allchannels.append(channel)

        # create array and transpose dimensions to match tensor style
        exr_arr = np.array(allchannels).transpose((0, 1, 2))
        return exr_arr

    if ndim == 1:
        # transform data to numpy
        channel = np.frombuffer(exr_file.channel('R', pt), dtype=np.float32)
        channel.shape = (size[1], size[0])  # Numpy arrays are (row, col)
        exr_arr = np.array(channel)
        return exr_arr


def load_meta(file_path):
    with open(file_path, "r") as f:  # 打开文件
        data = f.readlines()  # 读取文件
    meta = []
    for line in data:
        words = line.split(" ")
        instance = {}
        instance["index"] = int(words[0])
        instance["label"] = int(words[1])
        instance["instance_folder"] = words[2]
        instance["name"] = words[3]
        instance["scale"] = float(words[4])
        instance["material"] = int(words[5])
        instance["quaternion"] = np.array([float(words[6]), float(words[7]), float(words[8]), float(words[9])])
        instance["translation"] = np.array([float(words[10]), float(words[11]), float(words[12])])
        meta.append(instance)
    while len(meta) < 10:
        instance = {}
        instance["index"] = -1
        instance["label"] = -1
        instance["instance_folder"] = " "
        instance["name"] = " "
        instance["scale"] = -1.
        instance["material"] = -1
        instance["quaternion"] = np.array([0., 0., 0., 0.])
        instance["translation"] = np.array([0., 0., 0.])
        meta.append(instance)
    return meta


def IOUselection(pred_bbxes, gt_bbxes, threshold):
    device = pred_bbxes.device
    output_bbxes = torch.empty((0, 6)).to(device=device, dtype=torch.float)
    for pred_bbx in pred_bbxes:
        for gt_bbx in gt_bbxes:
            if pred_bbx[0] == gt_bbx[0] and pred_bbx[5] != 0 and pred_bbx[5] == gt_bbx[5]:
                iou = box_iou(pred_bbx[1: 5].unsqueeze(dim=0), gt_bbx[1: 5].unsqueeze(dim=0)).item()
                if iou > threshold:
                    output_bbxes = torch.cat((output_bbxes, pred_bbx.unsqueeze(dim=0)), dim=0)
    return output_bbxes


class Visualize:
    def __init__(self, object_dict, cam_intrinsic, resolution):
        '''
        object_dict is a dict store object labels, object names and object model path,
        example:
        object_dict = {
                    1: ["beaker_1", path]
                    2: ["dropper_1", path]
                    3: ["dropper_2", path]
                }
        '''
        self.objnode = {}
        self.render = pyrender.OffscreenRenderer(resolution[0], resolution[1])
        self.scene = pyrender.Scene()
        cam = pyrender.camera.IntrinsicsCamera(cam_intrinsic[0, 0],
                                               cam_intrinsic[1, 1],
                                               cam_intrinsic[0, 2],
                                               cam_intrinsic[1, 2],
                                               znear=0.05, zfar=100.0, name=None)
        self.intrinsic = cam_intrinsic
        Axis_align = np.array([[1, 0, 0, 0],
                               [0, -1, 0, 0],
                               [0, 0, -1, 0],
                               [0, 0, 0, 1]])
        self.nc = pyrender.Node(camera=cam, matrix=Axis_align)
        self.scene.add_node(self.nc)

        for obj_label in object_dict:
            objname = object_dict[obj_label][0]
            objpath = object_dict[obj_label][1]
            tm = trimesh.load(objpath)
            if isinstance(tm, trimesh.Scene):
                tm_list = tm.dump(concatenate=True)
            else:
                tm_list = tm

            mesh = pyrender.Mesh.from_trimesh(tm_list, smooth=False)
            node = pyrender.Node(mesh=mesh, matrix=np.eye(4))
            node.mesh.is_visible = False
            self.objnode[obj_label] = {"name": objname, "node": node, "mesh": tm_list}
            self.scene.add_node(node)
        self.cmp = self.color_map(N=len(object_dict))
        self.object_dict = object_dict

    def vis_oneview(self, ipt_im, obj_pose_dict, alpha=0.5, axis_len=30):
        '''
        Input:
            ipt_im: numpy [H, W, 3]
                input image
            obj_pose_dict:
                is a dict store object poses within input image
                example:
                poselist = {
                    15: numpy_pose 4X4,
                    37: numpy_pose 4X4,
                    39: numpy_pose 4X4,
                }
            alpha: float [0,1]
                alpha for labels' colormap on image
            axis_len: int
                pixel lengths for draw axis
        '''
        img = ipt_im.copy()
        for obj_label in obj_pose_dict:
            if obj_label in self.object_dict:
                pose = obj_pose_dict[obj_label]
                node = self.objnode[obj_label]['node']
                node.mesh.is_visible = True
                self.scene.set_pose(node, pose=pose)
        full_depth = self.render.render(self.scene, flags=pyrender.constants.RenderFlags.DEPTH_ONLY)
        for obj_label in obj_pose_dict:
            if obj_label in self.object_dict:
                node = self.objnode[obj_label]['node']
                node.mesh.is_visible = False
        for obj_label in self.object_dict:
            node = self.objnode[obj_label]['node']
            node.mesh.is_visible = False
        for obj_label in obj_pose_dict:
            if obj_label in self.object_dict:
                node = self.objnode[obj_label]['node']
                node.mesh.is_visible = True
                depth = self.render.render(self.scene, flags=pyrender.constants.RenderFlags.DEPTH_ONLY)
                node.mesh.is_visible = False
                mask = np.logical_and(
                    (np.abs(depth - full_depth) < 1e-6), np.abs(full_depth) > 0.2
                )
                if np.sum(mask) > 0:
                    color = self.cmp[obj_label - 1]
                    img[mask, :] = alpha * img[mask, :] + (1 - alpha) * color[:]
                    obj_pose = obj_pose_dict[obj_label]
                    obj_center = self.project2d(self.intrinsic, obj_pose[:3, -1])
                    rgb_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
                    for j in range(3):
                        obj_xyz_offset_2d = self.project2d(self.intrinsic, obj_pose[:3, -1] + obj_pose[:3, j] * 0.001)
                        obj_axis_endpoint = obj_center + (obj_xyz_offset_2d - obj_center) / np.linalg.norm(
                            obj_xyz_offset_2d - obj_center) * axis_len
                        cv2.arrowedLine(img, (int(obj_center[0]), int(obj_center[1])),
                                        (int(obj_axis_endpoint[0]), int(obj_axis_endpoint[1])), rgb_colors[j],
                                        thickness=2, tipLength=0.15)
        return img

    def color_map(self, N=256, normalized=False):
        def bitget(byteval, idx):
            return ((byteval & (1 << idx)) != 0)

        dtype = 'float32' if normalized else 'uint8'
        cmap = np.zeros((N, 3), dtype=dtype)
        for i in range(N):
            r = g = b = 0
            c = i
            for j in range(8):
                r = r | (bitget(c, 0) << 7 - j)
                g = g | (bitget(c, 1) << 7 - j)
                b = b | (bitget(c, 2) << 7 - j)
                c = c >> 3
            cmap[i] = np.array([r, g, b])
        cmap = cmap / 255 if normalized else cmap
        return cmap

    def project2d(self, intrinsic, point3d):
        return (intrinsic @ (point3d / point3d[2]))[:2]


# @profile(precision=4)
def label_to_rgb(label):
    '''Output RGB visualizations of the outlines' labels

    The labels of outlines have 3 classes: Background, Depth Outlines, Surface Normal Outlines which are mapped to
    Red, Green and Blue respectively.

    Args:
        label (torch.Tensor): Shape: (batchSize, 1, height, width). Each pixel contains an int with value of class.

    Returns:
        torch.Tensor: Shape (no. of images, 3, height, width): RGB representation of the labels
    '''
    if len(label.shape) == 4:
        # Shape: (batchSize, 1, height, width)
        rgbArray = torch.zeros((label.shape[0], 3, label.shape[2], label.shape[3]), dtype=torch.float)
        rgbArray[:, 0, :, :][label[:, 0, :, :] == 0] = 1
        rgbArray[:, 1, :, :][label[:, 0, :, :] == 1] = 1
        rgbArray[:, 2, :, :][label[:, 0, :, :] == 2] = 1
        # 3-黄色
        rgbArray[:, 0, :, :][label[:, 0, :, :] == 3] = 1
        rgbArray[:, 1, :, :][label[:, 0, :, :] == 3] = 1
        # 4-青色
        rgbArray[:, 1, :, :][label[:, 0, :, :] == 4] = 1
        rgbArray[:, 2, :, :][label[:, 0, :, :] == 4] = 1
        # 5-洋红色
        rgbArray[:, 0, :, :][label[:, 0, :, :] == 5] = 1
        rgbArray[:, 2, :, :][label[:, 0, :, :] == 5] = 1
        # 6-白色
        rgbArray[:, 0, :, :][label[:, 0, :, :] == 6] = 1
        rgbArray[:, 1, :, :][label[:, 0, :, :] == 6] = 1
        rgbArray[:, 2, :, :][label[:, 0, :, :] == 6] = 1
    if len(label.shape) == 3:
        # Shape: (1, height, width)
        rgbArray = torch.zeros((3, label.shape[1], label.shape[2]), dtype=torch.float)
        rgbArray[0, :, :][label[0, :, :] == 0] = 1
        rgbArray[1, :, :][label[0, :, :] == 1] = 1
        rgbArray[2, :, :][label[0, :, :] == 2] = 1
        # 3-黄色
        rgbArray[0, :, :][label[0, :, :] == 3] = 1
        rgbArray[1, :, :][label[0, :, :] == 3] = 1
        # 4-青色
        rgbArray[1, :, :][label[0, :, :] == 4] = 1
        rgbArray[2, :, :][label[0, :, :] == 4] = 1
        # 5-洋红色
        rgbArray[0, :, :][label[0, :, :] == 5] = 1
        rgbArray[2, :, :][label[0, :, :] == 5] = 1
        # 6-白色
        rgbArray[0, :, :][label[0, :, :] == 6] = 1
        rgbArray[1, :, :][label[0, :, :] == 6] = 1
        rgbArray[2, :, :][label[0, :, :] == 6] = 1

    return rgbArray


# @profile(precision=4)
def create_grid_image(inputs, outputs, labels, max_num_images_to_save=3):
    '''Make a grid of images for display purposes
    Size of grid is (3, N, 3), where each coloum belongs to input, output, label resp

    Args:
        inputs (Tensor): Batch Tensor of shape (B x C x H x W)
        outputs (Tensor): Batch Tensor of shape (B x H x W)
        labels (Tensor): Batch Tensor of shape (B x C x H x W)
        max_num_images_to_save (int, optional): Defaults to 3. Out of the given tensors, chooses a
            max number of imaged to put in grid

    Returns:
        numpy.ndarray: A numpy array with of input images arranged in a grid
    '''

    img_tensor = inputs[:max_num_images_to_save]
    output_tensor = torch.unsqueeze(torch.max(outputs[:max_num_images_to_save], 1)[1].float(), 1)
    output_tensor_rgb = label_to_rgb(output_tensor)
    label_tensor = labels[:max_num_images_to_save]
    label_tensor_rgb = label_to_rgb(label_tensor)

    images = torch.cat((img_tensor, output_tensor_rgb, label_tensor_rgb), dim=3)
    grid_image = make_grid(images, 1, normalize=True, scale_each=True)

    return grid_image


def parse_model(cam_intrinsic, resolution, obj_dir):
    objpathdict = {
        1: ["cup", os.path.join(obj_dir, "cup", "model.obj")],
        2: ["cylinder", os.path.join(obj_dir, "cylinder", "model.obj")],
        3: ["test_tube", os.path.join(obj_dir, "test_tube", "model.obj")],
        4: ["dish", os.path.join(obj_dir, "dish", "model.obj")],
        5: ["bottle", os.path.join(obj_dir, "bottle", "model.obj")],
    }
    visualizer = Visualize(objpathdict, cam_intrinsic, resolution)
    models_pcd_dict = {index: np.array(visualizer.objnode[index]['mesh'].vertices)
                       for index in visualizer.objnode}
    models_pcd = np.zeros((len(models_pcd_dict), 2048, 3))
    for m in models_pcd_dict:
        model = models_pcd_dict[m]
        models_pcd[m - 1] = model[np.random.randint(0, model.shape[0], 2048)]
    return models_pcd


def crop_img(img1, mask1, img2, mask2):
    bbox1 = torch.where(mask1)
    if torch.all(mask2 == 0):
        bbox2 = bbox1
    else:
        bbox2 = torch.where(mask2)

    y_min = min(bbox1[0].min(), bbox2[0].min())
    y_max = max(bbox1[0].max(), bbox2[0].max())
    x_min = min(bbox1[1].min(), bbox2[1].min())
    x_max = max(bbox1[1].max(), bbox2[1].max())

    cropped_img1 = img1[:, y_min: y_max, x_min: x_max]
    cropped_img2 = img2[:, y_min: y_max, x_min: x_max]

    original_aspect_ratio = img1.size(1) / img1.size(2)
    new_aspect_ratio = cropped_img1.size(1) / (cropped_img1.size(2) + 1e-7)

    if new_aspect_ratio > original_aspect_ratio:
        pad_height = 0
        pad_width = int(cropped_img1.size(1) / original_aspect_ratio - cropped_img1.size(2))
    else:
        pad_height = int(cropped_img1.size(2) * original_aspect_ratio - cropped_img1.size(1))
        pad_width = 0

    padding = nn.ConstantPad2d((0, pad_width, 0, pad_height), 0)
    padding_img1 = padding(cropped_img1)
    padding_img2 = padding(cropped_img2)

    resize = nn.Upsample((img1.size(1), img1.size(2)), mode='bilinear', align_corners=True)
    resize_img1 = resize(padding_img1.unsqueeze(0)).squeeze(0)
    resize_img2 = resize(padding_img2.unsqueeze(0)).squeeze(0)

    return resize_img1, resize_img2


def crop_img2(img1, mask1, img2, mask2):
    bbox1 = torch.where(mask1)
    if torch.all(mask2 == 0):
        bbox2 = bbox1
    else:
        bbox2 = torch.where(mask2)

    y1_min, y2_min = bbox1[0].min(), bbox2[0].min()
    y1_max, y2_max = bbox1[0].max(), bbox2[0].max()
    x1_min, x2_min = bbox1[1].min(), bbox2[1].min()
    x1_max, x2_max = bbox1[1].max(), bbox2[1].max()
    # w1, h1 = x1_max - x1_min, y1_max - y1_min
    # w2, h2 = x2_max - x2_min, y2_max - y2_min
    cx2, cy2 = ((x2_max + x2_min) / 2).to(torch.int), ((y2_max + y2_min) / 2).to(torch.int)
    cx1, cy1 = ((x1_max + x1_min) / 2).to(torch.int), ((y1_max + y1_min) / 2).to(torch.int)

    x_crop = max(torch.abs(x1_min - cx1), torch.abs(x2_min - cx1), torch.abs(x1_max - cx1), torch.abs(x2_max - cx1))
    y_crop = max(torch.abs(y1_max - cy1), torch.abs(y2_max - cy1), torch.abs(y1_min - cy1), torch.abs(y2_min - cy1))
    w = torch.ceil(max(x_crop, y_crop * (4 / 3)) * 2)
    h = torch.ceil(max(x_crop * (3 / 4), y_crop) * 2)
    x_crop_min = torch.ceil(cx1 - w / 2).to(torch.int)
    x_crop_max = (x_crop_min + w).to(torch.int)
    y_crop_min = torch.ceil(cy1 - h / 2).to(torch.int)
    y_crop_max = (y_crop_min + h).to(torch.int)

    cropped_img1 = img1[:, y_crop_min: y_crop_max, x_crop_min: x_crop_max]
    cropped_img2 = img2[:, y_crop_min: y_crop_max, x_crop_min: x_crop_max]
    cropped_img1 = F.interpolate(cropped_img1.unsqueeze(0), size=(240, 320), mode='bilinear', align_corners=True)
    cropped_img2 = F.interpolate(cropped_img2.unsqueeze(0), size=(240, 320), mode='bilinear', align_corners=True)

    return cropped_img1.squeeze(), cropped_img2.squeeze()


def quaternion_to_matrix2(quaternion):
    # from_quat()输入四元素格式为(x,y,z,w)
    r = R.from_quat(quaternion)
    return r.as_matrix()


def quaternion_to_matrix(quaternions):

    """
    Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


# def matrix2quaternion(m):
#     # numpy
#     tr = m[0, 0] + m[1, 1] + m[2, 2]
#     if tr > 0:
#         S = np.sqrt(tr + 1.0) * 2
#         qw = 0.25 * 5
#         qx = (m[2, 1] - m[1, 2]) / S
#         qy = (m[0, 2] - m[2, 0]) / S
#         qz = (m[1, 0] - m[0, 1]) / S
#     elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
#         S = np.sqrt(1. + m[0, 0] - m[1, 1] - m[2, 2]) * 2
#         qw = (m[2, 1] - m[1, 2]) / S
#         qx = 0.25 * S
#         qy = (m[0, 1] + m[1, 0]) / S
#         qz = (m[0, 2] + m[2, 0]) / S
#     elif m[1, 1] > m[2, 2]:
#         S = np.sqrt(1. + m[1, 1] - m[0, 0] - m[2, 2]) * 2
#         qw = (m[0, 2] - m[2, 0]) / S
#         qx = (m[0, 1] + m[1, 0]) / S
#         qy = 0.25 * S
#         qz = (m[1, 2] + m[2, 1]) / S
#     else:
#         S = np.sqrt(1. + m[2, 2] - m[0, 0] - m[1, 1]) * 2
#         qw = (m[1, 0] - m[0, 1]) / S
#         qx = (m[0, 2] + m[2, 0]) / S
#         qy = (m[1, 2] + m[2, 1]) / S
#         qz = 0.25 * S
#     return np.array([qw, qx, qy, qz])


def matrix2quaternion(m):
    # pytorch
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    qw, qx, qy, qz = 0, 0, 0, 0

    if tr > 0:
        S = torch.sqrt(tr + 1.0) * 2
        qw = 0.25 * S
        qx = (m[2, 1] - m[1, 2]) / S
        qy = (m[0, 2] - m[2, 0]) / S
        qz = (m[1, 0] - m[0, 1]) / S
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        S = torch.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        qw = (m[2, 1] - m[1, 2]) / S
        qx = 0.25 * S
        qy = (m[0, 1] + m[1, 0]) / S
        qz = (m[0, 2] + m[2, 0]) / S
    elif m[1, 1] > m[2, 2]:
        S = torch.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        qw = (m[0, 2] - m[2, 0]) / S
        qx = (m[0, 1] + m[1, 0]) / S
        qy = 0.25 * S
        qz = (m[1, 2] + m[2, 1]) / S
    else:
        S = torch.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        qw = (m[1, 0] - m[0, 1]) / S
        qx = (m[0, 2] + m[2, 0]) / S
        qy = (m[1, 2] + m[2, 1]) / S
        qz = 0.25 * S

    return torch.tensor([qw, qx, qy, qz]).to(m.device)


def ply_vtx(path):
    f = open(path)
    assert f.readline().strip() == "ply"
    # f.readline()
    f.readline()
    b = f.readline().split()
    N = int(f.readline().split()[2])
    while f.readline().strip() != "end_header":
        continue
    pts = []
    for _ in range(N):
        pts.append(np.float32(f.readline().split()[:3]))
    return np.array(pts)


if __name__ == "__main__":
    path = '/home/zl/DepthSensorSimulator/rendered_output/00000/0004_mask.exr'
    depth = exr_loader(path)
    print(depth.shape)

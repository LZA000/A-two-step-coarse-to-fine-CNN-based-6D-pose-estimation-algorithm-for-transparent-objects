import os

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.ops import RoIPool

from resnet import ResNet50
from aspp import build_aspp
from utils.utils import IOUselection, Visualize
from utils.loss import  SoftCrossEntropyLoss, loss_Rotation_with_cylindrical_symmetry,loss_Rotation, SymmetricLoss

_LABEL2MASK_THRESHOL = 100
dataset = "linemod"  # "linemod" or "sim"


class ChannelAttention(nn.Module):
    def __init__(self, inplanes):
        super(ChannelAttention, self).__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels=inplanes, out_channels=inplanes // 16,
                             kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_channels=inplanes // 16, out_channels=inplanes,
                             kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 全局平均池化 -> 全连接层 -> 激活函数
        x = self.avg_pool(x)
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))

        return x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(1, 1, kernel_size=kernel_size, padding=padding)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 最大池化 -> 卷积层 -> 激活函数
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = self.sigmoid(self.conv(max_out))
        return x


class FeatureExtraction(nn.Module):
    def __init__(self, output_stride=16):
        super(FeatureExtraction, self).__init__()
        BatachNorm = nn.BatchNorm2d

        self.resnet_rgb = ResNet50(output_stride, BatachNorm, pretrained=True, input_type='rgb')
        self.resnet_depth = ResNet50(output_stride, BatachNorm, pretrained=True, input_type='depth')

        self.aspp3 = build_aspp(inplanes=1024, output_stride=output_stride, BatchNorm=BatachNorm)
        self.aspp4 = build_aspp(inplanes=2048, output_stride=output_stride, BatchNorm=BatachNorm)

        self.att_spatial1 = SpatialAttention(7)
        self.att_spatial2 = SpatialAttention(7)
        self.att_channel3 = ChannelAttention(1024)
        self.att_channel4 = ChannelAttention(2048)

    def forward(self, input_rgb, input_depth):
        # encode layer0
        x_rgb = self.resnet_rgb.conv1(input_rgb)
        x_rgb = self.resnet_rgb.bn1(x_rgb)
        x_rgb = self.resnet_rgb.relu(x_rgb)
        x_rgb = self.resnet_rgb.maxpool(x_rgb)
        x_d = self.resnet_depth.conv1(input_depth)
        x_d = self.resnet_depth.bn1(x_d)
        x_d = self.resnet_depth.relu(x_d)
        x_d = self.resnet_depth.maxpool(x_d)

        # encode layer1
        x_rgb = self.resnet_rgb.layer1(x_rgb)
        x_d = self.resnet_depth.layer1(x_d)
        temp_rgb = x_rgb.mul(self.att_spatial1(x_rgb))
        temp_d = x_d.mul(self.att_spatial1(x_d))
        x_fuse1 = temp_rgb + temp_d
        x_rgb = x_rgb + temp_rgb
        x_d = x_d + temp_d

        # encode layer2
        x_rgb = self.resnet_rgb.layer2(x_rgb)
        x_d = self.resnet_depth.layer2(x_d)
        temp_rgb = x_rgb.mul(self.att_spatial2(x_rgb))
        temp_d = x_d.mul(self.att_spatial2(x_d))
        x_fuse2 = temp_rgb + temp_d
        x_rgb = x_rgb + temp_rgb
        x_d = x_d + temp_d

        # encode layer3
        x_rgb = self.resnet_rgb.layer3(x_rgb)
        x_rgb3 = x_rgb
        x_d = self.resnet_depth.layer3(x_d)
        temp_rgb = x_rgb.mul(self.att_channel3(x_rgb))
        temp_d = x_d.mul(self.att_channel3(x_d))
        x_fuse3 = temp_rgb + temp_d
        x_rgb = x_rgb + temp_rgb
        x_d = x_d + temp_d

        # encode layer4
        x_rgb = self.resnet_rgb.layer4(x_rgb)
        x_d = self.resnet_depth.layer4(x_d)
        temp_rgb = x_rgb.mul(self.att_channel4(x_rgb))
        temp_d = x_d.mul(self.att_channel4(x_d))
        x_fuse4 = temp_rgb + temp_d

        feat4_p = self.aspp4(x_fuse4)
        feat3_p = self.aspp3(x_fuse3)

        return feat4_p, feat3_p, x_fuse2, x_fuse1, x_rgb, x_rgb3


class SegmentationBranch(nn.Module):
    def __init__(self, num_classes=4, input_size=(224, 224)):
        super(SegmentationBranch, self).__init__()
        BatachNorm = nn.BatchNorm2d
        self.num_classes = num_classes
        self.input_size = input_size

        self.deconv_c1 = nn.Sequential(nn.Conv2d(256, 48, 1, bias=False),
                                       BatachNorm(48),
                                       nn.ReLU(inplace=True))
        self.deconv_c2 = nn.Sequential(nn.Conv2d(512, 48, 1, bias=False),
                                       BatachNorm(48),
                                       nn.ReLU(inplace=True))
        self.deconv_c3 = nn.Sequential(nn.Conv2d(256, 48, 1, bias=False),
                                       BatachNorm(48),
                                       nn.ReLU(inplace=True))
        self.last_conv = nn.Sequential(nn.Conv2d(400, 256, kernel_size=3,
                                                 stride=1, padding=1, bias=False),
                                       BatachNorm(256),
                                       nn.ReLU(inplace=True),
                                       nn.Dropout(0.0),
                                       nn.Conv2d(256, 256, 3,
                                                 1, 1, bias=False),
                                       BatachNorm(256),
                                       nn.ReLU(inplace=True),
                                       nn.Conv2d(256, self.num_classes, 3,
                                                 1, 1, bias=False))

    def forward(self, x_fuse1, x_fuse2, feat3_p, feat4_p):
        # # decode1 layer3
        feat3 = self.deconv_c1(feat3_p)
        feat = torch.cat((feat4_p, feat3), dim=1)
        feat = F.interpolate(feat, size=x_fuse2.size()[2:], mode='bilinear', align_corners=True)
        # decode1 layer2
        feat2 = self.deconv_c2(x_fuse2)
        feat = torch.cat((feat, feat2), dim=1)
        feat = F.interpolate(feat, size=x_fuse1.size()[2:], mode='bilinear', align_corners=True)
        # decode1 layer1
        feat1 = self.deconv_c3(x_fuse1)
        feat = torch.cat((feat, feat1), dim=1)
        feat = self.last_conv(feat)

        probability = F.interpolate(feat, size=self.input_size, mode='bilinear', align_corners=True)

        seg = torch.argmax(probability, dim=1)
        bbx = self.label2bbx(seg)

        return probability, seg, bbx

    def label2bbx(self, label):
        bbx = []
        bs, H, W = label.shape
        device = label.device
        label_repeat = label.view(bs, 1, H, W).repeat(1, self.num_classes, 1, 1).to(device)
        label_target = torch.linspace(0, self.num_classes - 1,
                                      self.num_classes).view(1, -1, 1, 1).repeat(bs, 1, H, W).to(device)
        mask = (label_repeat == label_target)
        for batch_id in range(mask.shape[0]):
            for cls_id in range(mask.shape[1]):
                if cls_id != 0:
                    y, x = torch.where(mask[batch_id, cls_id] != 0)
                    if y.numel() >= _LABEL2MASK_THRESHOL:
                        bbx.append([batch_id, torch.min(x).item(), torch.min(y).item(), torch.max(x).item(),
                                    torch.max(y).item(), cls_id])
        if len(bbx) != (mask.shape[0] * (mask.shape[1] - 1)):
            for i in range(mask.shape[0] * (mask.shape[1] - 1) - len(bbx)):
                bbx.append([0, 0, 0, 0, 0, 0])
        bbx = torch.tensor(bbx).to(device)
        return bbx


class TranslationBranch(nn.Module):
    def __init__(self, num_classes=5, input_size=(224, 224)):
        super(TranslationBranch, self).__init__()
        self.input_size = input_size
        self.num_classes = num_classes

        self.translation_conv = nn.Sequential(nn.Conv2d(256, 256, 3,
                                                        2, 0, bias=False),
                                              nn.BatchNorm2d(256),
                                              nn.ReLU(inplace=True),
                                              nn.Conv2d(256, 64, 3,
                                                        1, 1, bias=False),
                                              nn.BatchNorm2d(64),
                                              nn.ReLU(inplace=True)
                                              )
        self.flatten_t = nn.Flatten()
        self.Linear_t = nn.Sequential(
            nn.Linear(63 * 64, 2048),   # 240*320-->63, 480*640-->266
            nn.Linear(2048, 2048),
            nn.Linear(2048, self.num_classes-1)
        )

    def forward(self, x_rgb, x_rgb3):

        center_feature = x_rgb + x_rgb3

        center_feature = self.translation_conv(center_feature)
        t = self.flatten_t(center_feature)
        translation = self.Linear_t(t)

        return translation.view(-1, self.num_classes-1, 1)


class RotationBranch(nn.Module):
    def __init__(self, feature_dim=512, roi_shape=7, hidden_dim=4096, num_classes=4):
        super(RotationBranch, self).__init__()
        self.three_linear = nn.Sequential(nn.Linear(feature_dim * roi_shape * roi_shape, hidden_dim),
                                          nn.Linear(hidden_dim, hidden_dim),
                                          nn.Linear(hidden_dim, 4))  # num - 1

        # RoIPool output_size-裁减后输出的大小(height, width), spatial_scale-将框坐标映射到输入坐标的比例因子
        self.roi = RoIPool(output_size=(roi_shape, roi_shape), spatial_scale=1 / 16)
        self.flatten = nn.Flatten()

        self.last_conv1 = nn.Sequential(nn.Conv2d(256, 512, 3,
                                                  stride=1, padding=1, bias=False),
                                        nn.BatchNorm2d(512),
                                        nn.ReLU(),
                                        nn.Conv2d(512, 512, 3,
                                                  stride=1, padding=1, bias=False),
                                        nn.BatchNorm2d(512),
                                        nn.ReLU())

    def forward(self, x_rgb3, x_rgb4, bbx):
        quaternion = None
        # RoIPool(input[N,C,H,W], boxes) boxes(Tensor[K,5] or List[L,4])从(x1,y1,x2,y2)的框坐标提取区域，
        #                                 0 <= x1 < x2, 0 <= y1 < y2。
        roi_feature1 = self.roi(x_rgb3.float(), bbx.float())
        roi_feature2 = self.roi(x_rgb4.float(), bbx.float())
        roi_feature = roi_feature1 + roi_feature2

        roi_feature = self.last_conv1(roi_feature)

        roi_feature = self.flatten(roi_feature)

        quaternion = self.three_linear(roi_feature)
        return quaternion


class PoseNet(nn.Module):
    def __init__(self, cam_intrinsic,  obj_dir, num_classes=4, input_size=(240, 320)):
        super(PoseNet, self).__init__()
        self.cam_intrinsic = cam_intrinsic
        self.num_classes = num_classes
        self.iou_threshold = 0.7
        self.obj_dir = obj_dir
        self.models_pcd = torch.tensor(self.parse_model(self.cam_intrinsic, input_size))

        self.feature_extractor = FeatureExtraction()
        self.segmentation_branch = SegmentationBranch(num_classes=num_classes, input_size=input_size)
        self.translation_branch = TranslationBranch(num_classes=num_classes, input_size=input_size)
        self.rotation_branch = RotationBranch(num_classes=num_classes)

    def forward(self, sample):
        """

        :param sample: {'rgb': _rgb_tensor,
                        'depth': _depth_tensor,
                        'mask': _label_tensor,
                        'R': target_r,
                        'T': target_t,
                        'RTs':
                        'bbx': bbx}
        :return:
        """
        if self.training:
            loss_dict = {
                "loss_segmentation": 0,
                "loss_centermap": 0,
                "loss_R": 0
            }
            gt_bbx = sample['bbx']
            gt_bbx = self.getGTbbx(gt_bbx)
            rgb, depth = sample['rgb'], sample['depth']
            depth = torch.nan_to_num(depth)
            feat4, feat3, feat2, feat1, x_rgb, x_rgb3 = self.feature_extractor(rgb, depth)
            probability, segmentation, bbx = self.segmentation_branch(feat1, feat2, feat3, feat4)
            translation = self.translation_branch(feat4, feat3)
            bbx_select = IOUselection(bbx, gt_bbx, self.iou_threshold)
            quaternion = self.rotation_branch(feat3, feat4, bbx_select[:, :5])

            softcrossentropy_fn = SoftCrossEntropyLoss(smooth_factor=0.1)
            # a = sample['T'][:, :, 2].squeeze()
            # a1 = translation.squeeze().size()
            loss_dict["loss_centermap"] = F.l1_loss(translation.squeeze(), sample['T'][:, :, 2].squeeze().float())
            # loss_dict["loss_centermap"] = F.mse_loss(translation.squeeze(), sample['T'].squeeze().float())
            loss_dict["loss_segmentation"] = softcrossentropy_fn(probability, sample["mask"].long().squeeze(1))
            if bbx_select.shape[0] != 0:
                pred_Rs, label = self.estimateRotation(quaternion, bbx_select)
                gt_Rs = self.gtRotation(bbx_select, sample)

                loss_dict["loss_R"] = loss_Rotation_with_cylindrical_symmetry(pred_Rs, gt_Rs, label.long(),
                                                                              self.models_pcd)

                # loss_dict["loss_R"] = loss_Rotation(pred_Rs, gt_Rs, label.long(), self.models_pcd)
                # s_loss = SymmetricLoss()
                # loss_dict["loss_R"] = s_loss(pred_Rs, gt_Rs)

            return loss_dict, probability
        else:
            output_dir = None
            segmentation = None

            with torch.no_grad():
                rgb, depth = sample['rgb'], sample['depth']
                depth = torch.nan_to_num(depth)
                feat4, feat3, feat2, feat1, x_rgb, x_rgb3 = self.feature_extractor(rgb, depth)
                probability, segmentation, bbx = self.segmentation_branch(feat1, feat2, feat3, feat4)
                translation_z = self.translation_branch(feat4, feat3)
                translation_xy = self.compute_xy(segmentation, self.cam_intrinsic, translation_z, self.num_classes)
                translation = torch.cat((translation_xy, translation_z), dim=2)

                quaternion = self.rotation_branch(feat3, feat4, bbx[:, :5].float())

                pred_Rs, _ = self.estimateRotation(quaternion, bbx)

                # output_dir = self.generate_pose(pred_Rs, center_xy, center_z, bbx)
                output_dir = self.generate_pose(pred_Rs, translation, bbx)
                pred_quaternion = self.TransQuaternion(quaternion, bbx)

            return output_dir, segmentation, pred_quaternion

    def compute_xy(self, mask, K, z, num_classes):
        device = mask.device
        xy = torch.zeros(mask.size(0), num_classes - 1, 2)
        for bat in range(mask.size(0)):
            num = torch.unique(mask[bat])[1:]
            if num.size != 0:
                for n in num:
                    class_mask = (mask[bat] == n).int()

                    bbox = torch.where(class_mask)

                    y_min = bbox[0].min()
                    y_max = bbox[0].max()
                    x_min = bbox[1].min()
                    x_max = bbox[1].max()

                    cx, cy = ((x_max + x_min) / 2), ((y_max + y_min) / 2)

                    x = ((cx - K[0, 2]) / K[0, 0]) * z[bat][n - 1]
                    y = ((cy - K[1, 2]) / K[1, 1]) * z[bat][n - 1]
                    xy[bat][n - 1][0] = x
                    xy[bat][n - 1][1] = y
        xy = xy.to(device)
        return xy

    # def compute_xy(self, mask, K, z, num_classes):
    #     device = mask.device
    #     xy = torch.zeros(mask.size(0), num_classes - 1, 2)
    #     for bat in range(mask.size(0)):
    #         num = torch.unique(mask[bat])[1:]
    #         if num.size != 0:
    #             for n in num:
    #                 class_mask = (mask == num).int()
    #
    #                 bbox = torch.where(mask[bat])
    #
    #                 y_min = bbox[0].min()
    #                 y_max = bbox[0].max()
    #                 x_min = bbox[1].min()
    #                 x_max = bbox[1].max()
    #
    #                 cx, cy = ((x_max + x_min) / 2), ((y_max + y_min) / 2)
    #
    #                 x = ((cx - K[0, 2]) / K[0, 0]) * z[bat][num - 1]
    #                 y = ((cy - K[1, 2]) / K[1, 1]) * z[bat][num - 1]
    #                 xy[bat][num - 1][0] = x
    #                 xy[bat][num - 1][1] = y
    #     xy = xy.to(device)
    #     return xy

    def getGTbbx(self, gt_bbx):
        device = gt_bbx.device
        gt_bbx_c = gt_bbx.view(-1, gt_bbx.size(2))
        f_vall = []
        for i in range(gt_bbx.size(0)):
            f_vall.append(torch.full((gt_bbx.size(1), 1), i))
        fv = torch.cat(f_vall, 0).to(device)
        gt_bbx = torch.cat((fv, gt_bbx_c), 1)
        return gt_bbx

    def gtRotation(self, filter_bbx, input_dict):
        N_filter_bbx = filter_bbx.shape[0]
        gt_Rs = torch.zeros(N_filter_bbx, 3, 3)
        for idx, bbx in enumerate(filter_bbx):
            batch_id = int(bbx[0].item())
            cls = int(bbx[5].item())
            if cls != 0:
                if dataset == 'linemod':
                    gt_Rs[idx] = input_dict['R'][batch_id]
                elif dataset == 'sim':
                    gt_Rs[idx] = input_dict['R'][batch_id][cls - 1]
        return gt_Rs

    def estimateRotation(self, quaternion_map, filter_bbx):
        """
        :param quaternion_map: a tensor [batch_size, num_classes * 3, height, width]
        :param filter_bbx: N_filter_bbx * 6 (batch_ids, x1, y1, x2, y2, cls)
        :return:
        """
        device = quaternion_map.device
        N_filter_bbx = filter_bbx.shape[0]
        pred_Rs = torch.zeros(N_filter_bbx, 3, 3)
        label = []
        for idx, bbx in enumerate(filter_bbx):
            cls = int(bbx[5].item())
            if cls != 0:
                quaternion = quaternion_map[idx]
                quaternion = F.normalize(quaternion, dim=0)
                pred_Rs[idx] = self.quaternion_to_matrix(quaternion)
                label.append(cls)
        label = torch.tensor(label)
        return pred_Rs, label

    def quaternion_to_matrix(self, quaternions):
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

    def generate_pose(self, pred_Rs, t, bbxs):
        """
        pred_Rs: a tensor [pred_bbx_size, 3, 3]
        pred_centers: [batch_size, num_classes, 2]
        pred_depths: a tensor [batch_size, num_classes]
        bbx: a tensor [pred_bbx_size, 6]
        """
        output_dict = {}
        for idx, bbx in enumerate(bbxs):
            bs, _, _, _, _, obj_id = bbx
            if obj_id != 0:
                R = pred_Rs[idx].numpy()
                T = t[bs][obj_id-1].detach().cpu().numpy()
                if np.any(R != 0):
                    if bs.item() not in output_dict:
                        output_dict[bs.item()] = {}
                    output_dict[bs.item()][obj_id.item()] = np.vstack((np.hstack((R, T.reshape(3, 1))),
                                                                       np.array([[0, 0, 0, 1]])))
        return output_dict

    # def generate_pose(self, pred_Rs, pred_centers, pred_depths, bbxs):
    #     """
    #     pred_Rs: a tensor [pred_bbx_size, 3, 3]
    #     pred_centers: [batch_size, num_classes, 2]
    #     pred_depths: a tensor [batch_size, num_classes]
    #     bbx: a tensor [pred_bbx_size, 6]
    #     """
    #     output_dict = {}
    #     for idx, bbx in enumerate(bbxs):
    #         # print(idx,bbx)
    #         bs, _, _, _, _, obj_id = bbx
    #         if obj_id != 0:
    #             R = pred_Rs[idx].numpy()
    #             center = pred_centers[bs, obj_id - 1].numpy()
    #             depth = pred_depths[bs, obj_id - 1].numpy()
    #             # center = pred_centers[bs].numpy()
    #             # depth = pred_depths[bs].numpy()
    #             if (center ** 2).sum().item() != 0:
    #                 T = np.linalg.inv(self.cam_intrinsic) @ np.array([center[0], center[1], 1]) * depth
    #                 T = T[:, np.newaxis]
    #                 if bs.item() not in output_dict:
    #                     output_dict[bs.item()] = {}
    #                 output_dict[bs.item()][obj_id.item()] = np.vstack((np.hstack((R, T)), np.array([[0, 0, 0, 1]])))
    #     return output_dict

    def TransQuaternion(self, quaternion, bbxs):
        quat = {}
        for idx, bbx in enumerate(bbxs):
            bs, _, _, _, _, obj_id = bbx
            if obj_id != 0:
                if bs.item() not in quat:
                    quat[bs.item()] = {}
                q = F.normalize(quaternion[idx], dim=0)
                quat[bs.item()][obj_id.item()] = q.detach().cpu().numpy()
        return quat

    def parse_model(self, cam_intrinsic, resolution):
        objpathdict = {
            1: ["cup", os.path.join(self.obj_dir, "cup", "model.obj")],
            2: ["cylinder", os.path.join(self.obj_dir, "cylinder", "model.obj")],
            3: ["test_tube", os.path.join(self.obj_dir, "test_tube", "model.obj")],
            4: ["dish", os.path.join(self.obj_dir, "dish", "model.obj")],
            5: ["bottle", os.path.join(self.obj_dir, "bottle", "model.obj")],
        }
        self.visualizer = Visualize(objpathdict, cam_intrinsic, resolution)
        models_pcd_dict = {index: np.array(self.visualizer.objnode[index]['mesh'].vertices)
                           for index in self.visualizer.objnode}
        models_pcd = np.zeros((len(models_pcd_dict), 1024, 3))
        for m in models_pcd_dict:
            model = models_pcd_dict[m]
            models_pcd[m - 1] = model[np.random.randint(0, model.shape[0], 1024)]
        return models_pcd

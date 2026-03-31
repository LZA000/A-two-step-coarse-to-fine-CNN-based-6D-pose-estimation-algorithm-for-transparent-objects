import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights, resnet18, ResNet18_Weights
from scipy.spatial.transform import Rotation as R
import numpy as np


class Pose_Refiner(nn.Module):
    def __init__(self):
        super(Pose_Refiner, self).__init__()

        self.rgb_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.render_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.quat_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # self.rgb_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        # self.render_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        # self.quat_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

        self.zhead_conv = nn.Conv2d(257, 256, 3, 1, 1)
        self.xyhead_conv = nn.Conv2d(259, 256, 3, 1, 1)
        self.qhead_conv = nn.Conv2d(260, 256, 3, 1, 1)
        # self.zhead_conv = nn.Conv2d(1025, 1024, 3, 1, 1)
        # self.xyhead_conv = nn.Conv2d(1027, 1024, 3, 1, 1)
        # self.qhead_conv = nn.Conv2d(1028, 1024, 3, 1, 1)

        self.flatten_z = nn.Flatten()
        self.flatten_xy = nn.Flatten()
        self.flatten_q = nn.Flatten()
        self.Linear_z = nn.Sequential(
            nn.Linear(768, 256),  # 28  63 * 64
            nn.Linear(256, 128),
            nn.Linear(128, 1)
        )
        self.Linear_xy = nn.Sequential(
            nn.Linear(768, 256),  # 28  63 * 64
            nn.Linear(256, 128),
            nn.Linear(128, 2)
        )
        self.Linear_q = nn.Sequential(
            nn.Linear(768, 256),  # 28  63 * 64
            nn.Linear(256, 128),
            nn.Linear(128, 4)
        )

        self.zhead = nn.Sequential(
            nn.Conv2d(512, 256, 3, 1, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 2, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.xyhead = nn.Sequential(
            nn.Conv2d(512, 256, 3, 1, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 2, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.qhead = nn.Sequential(
            nn.Conv2d(512, 256, 3, 1, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 2, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        # self.zhead = nn.Sequential(
        #     nn.Conv2d(2048, 1024, 3, 1, 1, bias=False),
        #     nn.BatchNorm2d(1024),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(1024, 256, 3, 2, 0, bias=False),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 64, 3, 1, 1, bias=False),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(inplace=True)
        # )
        # self.xyhead = nn.Sequential(
        #     nn.Conv2d(2048, 1024, 3, 1, 1, bias=False),
        #     nn.BatchNorm2d(1024),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(1024, 256, 3, 2, 0, bias=False),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 64, 3, 1, 1, bias=False),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(inplace=True)
        # )
        # self.qhead = nn.Sequential(
        #     nn.Conv2d(2048, 1024, 3, 1, 1, bias=False),
        #     nn.BatchNorm2d(1024),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(1024, 256, 3, 2, 0, bias=False),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 64, 3, 1, 1, bias=False),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(inplace=True)
        # )

    def forward(self, rgb, rendered, pred_pose):
        e11 = self.rgb_model.conv1(rgb)
        e11 = self.rgb_model.bn1(e11)
        e11 = self.rgb_model.relu(e11)
        e11 = self.rgb_model.maxpool(e11)
        e11 = self.rgb_model.layer1(e11)
        # e11 = self.rgb_model.layer2(e11)
        # e11 = self.rgb_model.layer3(e11)
        # e11 = self.rgb_model.layer4(e11)

        e12 = self.render_model.conv1(rendered)
        e12 = self.render_model.bn1(e12)
        e12 = self.render_model.relu(e12)
        e12 = self.render_model.maxpool(e12)
        e12 = self.render_model.layer1(e12)
        # e12 = self.render_model.layer2(e12)
        # e12 = self.render_model.layer3(e12)
        # e12 = self.render_model.layer4(e12)

        e2 = e11 - e12
        e2 = self.rgb_model.layer2(e2)
        e2 = self.rgb_model.layer3(e2)
        # # e2 = self.rgb_model.layer4(e2)

        z_pred = pred_pose[:, 2, 3].view(rgb.size(0), -1)
        z_pred = z_pred.unsqueeze(2).unsqueeze(3)
        z_pred = z_pred.expand(-1, -1, e2.size(2), e2.size(3))
        z = torch.cat((e2, z_pred), dim=1)
        z = self.zhead_conv(z)
        z = self.rgb_model.layer4(z)
        z = self.zhead(z)
        z = self.flatten_z(z)
        z = self.Linear_z(z)
        z_add = z.unsqueeze(2).unsqueeze(3)
        z_add = z_add.expand(-1, -1, e2.size(2), e2.size(3))

        x_pred = pred_pose[:, 0, 3].view(rgb.size(0), -1)
        x_pred = x_pred.unsqueeze(2).unsqueeze(3)
        x_pred = x_pred.expand(-1, -1, e2.size(2), e2.size(3))
        y_pred = pred_pose[:, 1, 3].view(rgb.size(0), -1)
        y_pred = y_pred.unsqueeze(2).unsqueeze(3)
        y_pred = y_pred.expand(-1, -1, e2.size(2), e2.size(3))
        xy = torch.cat((e2, z_add, x_pred, y_pred), dim=1)
        xy = self.xyhead_conv(xy)
        xy = self.render_model.layer4(xy)
        xy = self.xyhead(xy)
        xy = self.flatten_xy(xy)
        xy = self.Linear_xy(xy)

        r_pred = R.from_matrix(pred_pose[:, :3, :3].detach().cpu().numpy())
        q_pred = r_pred.as_quat()
        q = np.reshape(q_pred, (rgb.size(0), -1))
        q = torch.from_numpy(q).float().to(rgb.device)
        q = q.unsqueeze(2).unsqueeze(3)
        q = q.expand(-1, -1, e2.size(2), e2.size(3))
        q = torch.cat((e2, q), dim=1)
        q = self.qhead_conv(q)
        q = self.quat_model.layer4(q)
        q = self.qhead(q)
        q = self.flatten_q(q)
        q = self.Linear_q(q)

        return xy, z, q


if __name__ == '__main__':
    xr1 = torch.zeros(2, 3, 240, 320)
    xr2 = torch.zeros(2, 3, 240, 320)
    pose = torch.zeros(2, 4, 4)
    model = Pose_Refiner()
    a = model(xr1, xr2, pose)

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights, resnet18, ResNet18_Weights
from scipy.spatial.transform import Rotation as R
import numpy as np


class Pose_Refiner(nn.Module):
    def __init__(self, num_classes=6):
        super(Pose_Refiner, self).__init__()
        self.num_classes = num_classes

        # self.rgb_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # self.render_model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.rgb_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.render_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        self.conv_d = nn.Conv2d(2048, 512, 1, 1)

        self.fc_zhead = nn.Sequential(nn.Linear(517, 256),
                                      nn.ReLU(),
                                      nn.Linear(256, 256),
                                      nn.ReLU(),
                                      nn.Linear(256, 1 * (num_classes - 1)))

        self.fc_xyhead_1 = nn.Linear(512, 253)
        self.fc_xyhead_2 = nn.Sequential(nn.Linear(268, 128),
                                         nn.ReLU(),
                                         nn.Linear(128, 128),
                                         nn.ReLU(),
                                         nn.Linear(128, 2 * (num_classes - 1)))
        self.fc_Rhead_1 = nn.Linear(512, 252)
        self.fc_Rhead_2 = nn.Sequential(nn.Linear(272, 128),
                                        nn.ReLU(),
                                        nn.Linear(128, 128),
                                        nn.ReLU(),
                                        nn.Linear(128, 4 * (num_classes - 1)))

    def forward(self, rgb, rendered, pred_pose, pred_quat):
        e11 = self.rgb_model.conv1(rgb)
        e11 = self.rgb_model.bn1(e11)
        e11 = self.rgb_model.relu(e11)
        e11 = self.rgb_model.maxpool(e11)
        e11 = self.rgb_model.layer1(e11)
        e11 = self.rgb_model.layer2(e11)
        e11 = self.rgb_model.layer3(e11)
        e11 = self.rgb_model.layer4(e11)

        e12 = self.render_model.conv1(rendered)
        e12 = self.render_model.bn1(e12)
        e12 = self.render_model.relu(e12)
        e12 = self.render_model.maxpool(e12)
        e12 = self.render_model.layer1(e12)
        e12 = self.render_model.layer2(e12)
        e12 = self.render_model.layer3(e12)
        e12 = self.render_model.layer4(e12)

        e2 = e11 - e12
        e2 = self.rgb_model.avgpool(e2)
        e2 = self.conv_d(e2)
        e2 = e2.view(rgb.size(0), -1)

        z_pred = pred_pose[:, :, 2, 3].view(rgb.size(0), -1)
        z = torch.cat((e2, z_pred), dim=1)
        z = self.fc_zhead(z)

        x_pred = pred_pose[:, :, 0, 3].view(rgb.size(0), -1)
        y_pred = pred_pose[:, :, 1, 3].view(rgb.size(0), -1)
        e2_z = self.fc_xyhead_1(e2)
        xy = torch.cat((e2_z, z, x_pred, y_pred), dim=1)
        xy = self.fc_xyhead_2(xy)

        # r_pred = R.from_matrix(pred_pose[:, :, 3, :3].detach().cpu().numpy())
        # q_pred = r_pred.as_quat()
        q = pred_quat.view(rgb.size(0), -1)
        # q = np.reshape(q_pred, (rgb.size(0), -1))
        # q = torch.from_numpy(q).float().to(rgb.device)
        e2_q = self.fc_Rhead_1(e2)
        q = torch.cat((e2_q, q), dim=1)
        q = self.fc_Rhead_2(q)

        return (xy.reshape(rgb.size(0), self.num_classes - 1, 2), z.unsqueeze(-1),
                q.reshape(rgb.size(0), self.num_classes - 1, 4))


if __name__ == '__main__':
    xr1 = torch.zeros(2, 3, 240, 320)
    xr2 = torch.zeros(2, 3, 240, 320)
    pose = torch.zeros(2, 3, 4, 4)
    quat = torch.zeros(2, 3, 4)
    model = Pose_Refiner(num_classes=4)
    a = model(xr1, xr2, pose, quat)

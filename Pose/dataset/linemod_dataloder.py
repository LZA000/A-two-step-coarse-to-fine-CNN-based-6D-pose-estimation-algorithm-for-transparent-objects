import numpy as np
import cv2
import yaml
import json
from PIL import Image
import random

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from utils.ex_bbox import label2bbx


class PoseDataset(Dataset):
    def __init__(self, mode, num, add_noise, root, num_classes, refine, transform):
        self.objlist = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        self.mode = mode

        self.list_rgb = []
        self.list_depth = []
        self.list_label = []
        self.list_obj = []
        self.list_rank = []
        self.meta = {}
        self.pt = {}
        self.root = root
        self.refine = refine
        self.transform = transform
        self.num_classes = num_classes

        item_count = 0
        for item in self.objlist:
            if self.mode == 'train':
                input_file = open('{0}/data/{1}/train.txt'.format(self.root, '%02d' % item))
            else:
                input_file = open('{0}/data/{1}/test.txt'.format(self.root, '%02d' % item))

            while 1:
                item_count += 1
                input_line = input_file.readline()
                # if self.mode == 'test' and item_count % 10 != 0:
                if self.mode == 'test' and item_count == 119:
                    continue
                if not input_line:
                    break
                if input_line[-1:] == '\n':
                    input_line = input_line[:-1]
                self.list_rgb.append('{0}/data/{1}/rgb/{2}.png'.format(self.root, '%02d' % item, input_line))
                self.list_depth.append('{0}/data/{1}/depth/{2}.png'.format(self.root, '%02d' % item, input_line))
                if self.mode == 'eval':
                    self.list_label.append(
                        '{0}/segnet_results/{1}_label/{2}_label.png'.format(self.root, '%02d' % item, input_line))
                else:
                    self.list_label.append(
                        '{0}/data/{1}/mask/{2}.png'.format(self.root, '%02d' % item, input_line))
                self.list_obj.append(item)
                self.list_rank.append(int(input_line))

            meta_file = open('{0}/data/{1}/gt.yml'.format(self.root, '%02d' % item), 'r')
            self.meta[item] = yaml.safe_load(meta_file)

            print("Object {0} buffer loaded".format(item))

        self.length = len(self.list_rgb)

        self.cam_cx = 320.8178405761719
        self.cam_cy = 238.266845703125
        self.cam_fx = 605.5621337890625
        self.cam_fy = 605.0892944335938

        self.xmap = np.array([[j for i in range(640)] for j in range(480)])
        self.ymap = np.array([[i for i in range(640)] for j in range(480)])

        self.num = num
        self.add_noise = add_noise
        self.trancolor = transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.border_list = [-1, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600, 640, 680]
        self.num_pt_mesh_large = 500
        self.num_pt_mesh_small = 500
        self.symmetry_obj_idx = [1, 2, 3, 4]

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        img = Image.open(self.list_rgb[index])
        ori_img = np.array(img)
        # img = cv2.imread(self.list_rgb[index])
        # ori_img = img
        depth = np.array(Image.open(self.list_depth[index])) / 1000
        # depth = cv2.imread(self.list_depth[index])[:, :, 0] / 1000
        depth[depth > 2] = 0
        label = np.array(Image.open(self.list_label[index]))
        obj = self.list_obj[index]
        rank = self.list_rank[index]

        if obj == 999:
            for i in range(0, len(self.meta[obj][rank])):
                if self.meta[obj][rank][i]['obj_id'] == 2:
                    meta = self.meta[obj][rank][i]
                    break
        else:
            meta = self.meta[obj][rank][0]

        img = np.array(img)[:, :, :3]
        img = np.transpose(img, (2, 0, 1))
        img_masked = img

        target_r = np.resize(np.array(meta['cam_R_m2c']), (3, 3))
        target_t = np.array(meta['cam_t_m2c'])

        if self.transform:
            det_tf = self.transform.to_deterministic()
            _rgb = det_tf.augment_image(ori_img)
            _depth = det_tf.augment_image(depth)
            _label = det_tf.augment_image(label)

        # RTs = np.zeros((self.num_classes-1, 4, 4))
        # RTs[:, 3, 3] = 1
        # T = np.zeros((self.num_classes - 1, 3))
        #
        # RTs[obj - 1, :3, :3] = target_r
        # RTs[obj - 1, :3, 3] = target_t
        # T[obj - 1] = target_t
        num = np.unique(label)[-1]
        RTs = np.zeros((self.num_classes-1, 4, 4))
        RTs[num-1, 3, 3] = 1
        T = np.zeros((self.num_classes - 1, 3))

        RTs[num-1, :3, :3] = target_r
        RTs[num-1, :3, 3] = target_t
        T[num-1] = target_t

        _rgb_tensor = transforms.ToTensor()(_rgb)
        _depth_tensor = transforms.ToTensor()(_depth).float()
        _label_tensor = (transforms.ToTensor()(_label)[0, :, :].unsqueeze(0) * 255).to(torch.int)
        target_r = torch.from_numpy(target_r)
        target_t = torch.from_numpy(T)
        RTs = torch.from_numpy(RTs)

        bbx = label2bbx(_label_tensor, self.num_classes)

        sample = {'rgb': _rgb_tensor,
                  'depth': _depth_tensor,
                  'mask': _label_tensor,
                  'R': target_r,
                  'T': target_t,
                  'RTs': RTs,
                  'bbx': bbx}

        return sample

    def get_sym_list(self):
        return self.symmetry_obj_idx

    def get_num_points_mesh(self):
        if self.refine:
            return self.num_pt_mesh_large
        else:
            return self.num_pt_mesh_small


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


def mask_to_bbox(mask):
    mask = mask.astype(np.uint8)
    _, contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    x = 0
    y = 0
    w = 0
    h = 0
    for contour in contours:
        tmp_x, tmp_y, tmp_w, tmp_h = cv2.boundingRect(contour)
        if tmp_w * tmp_h > w * h:
            x = tmp_x
            y = tmp_y
            w = tmp_w
            h = tmp_h
    return [x, y, w, h]


border_list = [-1, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600, 640, 680]
img_width = 480
img_length = 640


def get_bbox(bbox):
    bbx = [bbox[1], bbox[1] + bbox[3], bbox[0], bbox[0] + bbox[2]]
    if bbx[0] < 0:
        bbx[0] = 0
    if bbx[1] >= 480:
        bbx[1] = 479
    if bbx[2] < 0:
        bbx[2] = 0
    if bbx[3] >= 640:
        bbx[3] = 639
    rmin, rmax, cmin, cmax = bbx[0], bbx[1], bbx[2], bbx[3]
    r_b = rmax - rmin
    for tt in range(len(border_list)):
        if r_b > border_list[tt] and r_b < border_list[tt + 1]:
            r_b = border_list[tt + 1]
            break
    c_b = cmax - cmin
    for tt in range(len(border_list)):
        if c_b > border_list[tt] and c_b < border_list[tt + 1]:
            c_b = border_list[tt + 1]
            break
    center = [int((rmin + rmax) / 2), int((cmin + cmax) / 2)]
    rmin = center[0] - int(r_b / 2)
    rmax = center[0] + int(r_b / 2)
    cmin = center[1] - int(c_b / 2)
    cmax = center[1] + int(c_b / 2)
    if rmin < 0:
        delt = -rmin
        rmin = 0
        rmax += delt
    if cmin < 0:
        delt = -cmin
        cmin = 0
        cmax += delt
    if rmax > 480:
        delt = rmax - 480
        rmax = 480
        rmin -= delt
    if cmax > 640:
        delt = cmax - 640
        cmax = 640
        cmin -= delt
    return rmin, rmax, cmin, cmax


if __name__ == '__main__':
    # import meshio
    # path = '/home/zl/data/LINEMOD/models/obj_05.ply'
    # out = '/home/zl/data/LINEMOD/models/obj_05.ply'
    #
    # mesh = meshio.read(path)
    # meshio.write(out, mesh, binary=False)

    from torch.utils.data import DataLoader
    from imgaug import augmenters as iaa

    root = '/home/zl/data/LINEMOD'
    num_points = 500
    noise_trans = 0.03
    refine_start = False

    augs_test = iaa.Sequential([
        iaa.Resize({
            "height": 240,
            "width": 320
        }, interpolation='nearest'),
    ])

    dataset = PoseDataset(mode='train', num=num_points, add_noise=True, root=root,
                          noise_trans=noise_trans, refine=refine_start, transform=augs_test)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

    for data in dataloader:
        sample = data
        rgb = sample['rgb']
        depth = sample['depth']
        mask = sample['mask']
        r = sample['R']
        t = sample['T']
        print(f'img shape: {rgb.shape}, \tdepth: {depth.shape}, \tmask: {mask.shape},'
              f' \tr :{r.shape}, \tt: {t.shape}')

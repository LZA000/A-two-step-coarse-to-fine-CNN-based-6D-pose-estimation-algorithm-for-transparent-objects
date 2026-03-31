import os
import glob
from PIL import Image
import open3d as o3d

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class RenfinerDataset(Dataset):
    def __init__(self,
                 root_dir='',
                 transform=None):
        super().__init__()
        self.root_dir = root_dir

        self.transform = transform

        self._datalist_rgb = []
        self._datalist_render = []
        # self._datalist_point = []
        self._datalist_gtmask = []
        self._datalist_RTs = []
        self._datalist_gtRTs = []
        self._datalist_Quat = []

        self._extension_rgb = ['-img.png']
        self._extension_render = ['-render.png']
        # self._extension_point = ['-point.pcd']
        self._extension_gtmask = ['-gt-mask.png']
        self._extension_RTs = ['-pred-pose.npy']
        self._extension_gtRTs = ['-gt-pose.npy']
        self._extension_Quat = ['-pred-quat.npy']

        self._create_lists_filenames(self.root_dir)

    def __len__(self):
        return len(self._datalist_rgb)

    def __getitem__(self, index):
        rgb_path = self._datalist_rgb[index]
        _rgb = Image.open(rgb_path).convert('RGB')
        _rgb = np.array(_rgb)

        render_path = self._datalist_render[index]
        _render = Image.open(render_path)
        _render = np.array(_render)
        _render = _render.astype(np.float32) / 1000

        # point_path = self._datalist_point[index]
        # _point = o3d.io.read_point_cloud(point_path)
        # _point = np.asarray(_point.points)

        gtmask_path = self._datalist_gtmask[index]
        _gtmask = Image.open(gtmask_path)
        _gtmask = np.array(_gtmask)

        RTs_path = self._datalist_RTs[index]
        _RTs = np.load(RTs_path, allow_pickle=True)

        gtRTs_path = self._datalist_gtRTs[index]
        _gtRTs = np.load(gtRTs_path, allow_pickle=True)

        Quat_path = self._datalist_Quat[index]
        _Quat = np.load(Quat_path, allow_pickle=True)

        if self.transform:
            det_tf = self.transform.to_deterministic()
            _rgb = det_tf.augment_image(_rgb)
            _render = det_tf.augment_image(_render)
            _gtmask = det_tf.augment_image(_gtmask)

        _rgb_copy = _rgb.copy()
        _rgb_tensor = transforms.ToTensor()(_rgb_copy)
        _render_copy = _render
        _render_tensor = transforms.ToTensor()(_render_copy)
        # _point_copy = _point
        # _point_copy = torch.from_numpy(_point_copy)
        _gtmask_copy = _gtmask.copy()
        _gtmask_tensor = torch.from_numpy(_gtmask_copy).squeeze()

        sample = {'rgb': _rgb_tensor,
                  'render': _render_tensor,
                  # 'point': _point_copy.float(),
                  'RTs': _RTs,
                  'gtRTs': _gtRTs,
                  'quaternion': _Quat,
                  'gt_mask': _gtmask_tensor}

        return sample

    def _create_lists_filenames(self, root_dir):
        assert os.path.isdir(root_dir), 'Dataloader given root directory that does not exist: "%s"' % (root_dir)
        for ext in self._extension_rgb:
            rgb_search_str = os.path.join(root_dir, '*' + ext)
            rgb_paths = sorted(glob.glob(rgb_search_str))
            self._datalist_rgb = self._datalist_rgb + rgb_paths
        num_rgb = len(self._datalist_rgb)
        if num_rgb == 0:
            raise ValueError('No RGBs found in given directory. Searched in dir: {} '.format(rgb_search_str))

        for ext in self._extension_render:
            render_search_str = os.path.join(root_dir, '*' + ext)
            render_paths = sorted(glob.glob(render_search_str))
            self._datalist_render = self._datalist_render + render_paths
        num_render = len(self._datalist_render)
        if num_render == 0:
            raise ValueError('No Renders found in given directory. Searched in dir: {} '.format(render_search_str))
        if num_render != num_rgb:
            raise ValueError('The number of render images and rgb images do not match. Please check data,' +
                             'found {} render images and {} rgb images in dirs:\n'.format(num_render,
                                                                                          num_rgb) +
                             'render images: {}\nrgb images: {}\n'.format(root_dir, root_dir))

        # for ext in self._extension_point:
        #     point_search_str = os.path.join(root_dir, '*' + ext)
        #     point_paths = sorted(glob.glob(point_search_str))
        #     self._datalist_point = self._datalist_point + point_paths
        # num_point = len(self._datalist_point)
        # if num_point == 0:
        #     raise ValueError('No Point Cloud found in given directory. Searched in dir: {} '.format(point_search_str))
        # if num_point != num_rgb:
        #     raise ValueError('The number of Point Cloud and rgb images do not match. Please check data,' +
        #                      'found {} Point Cloud and {} rgb images in dirs:\n'.format(num_point,
        #                                                                                 num_rgb) +
        #                      'Point Cloud: {}\nrgb images: {}\n'.format(root_dir, root_dir))

        for ext in self._extension_RTs:
            RTs_search_str = os.path.join(root_dir, '*' + ext)
            RTs_paths = sorted(glob.glob(RTs_search_str))
            self._datalist_RTs = self._datalist_RTs + RTs_paths
        num_RTs = len(self._datalist_RTs)
        if num_RTs == 0:
            raise ValueError('No RTs found in given directory. Searched in dir: {} '.format(RTs_search_str))
        if num_RTs != num_rgb:
            raise ValueError('The number of pred poses and rgb images do not match. Please check data,' +
                             'found {} pred poses and {} rgb images in dirs:\n'.format(num_RTs,
                                                                                       num_rgb) +
                             'pred poses: {}\nrgb images: {}\n'.format(root_dir, root_dir))

        for ext in self._extension_gtRTs:
            gtRTs_search_str = os.path.join(root_dir, '*' + ext)
            gtRTs_paths = sorted(glob.glob(gtRTs_search_str))
            self._datalist_gtRTs = self._datalist_gtRTs + gtRTs_paths
        num_gtRTs = len(self._datalist_gtRTs)
        if num_gtRTs == 0:
            raise ValueError('No RTs found in given directory. Searched in dir: {} '.format(gtRTs_search_str))
        if num_gtRTs != num_rgb:
            raise ValueError('The number of pred poses and rgb images do not match. Please check data,' +
                             'found {} pred poses and {} rgb images in dirs:\n'.format(num_gtRTs,
                                                                                       num_rgb) +
                             'pred poses: {}\nrgb images: {}\n'.format(root_dir, root_dir))

        for ext in self._extension_Quat:
            Quat_search_str = os.path.join(root_dir, '*' + ext)
            Quat_paths = sorted(glob.glob(Quat_search_str))
            self._datalist_Quat = self._datalist_Quat + Quat_paths
        num_Quat = len(self._datalist_Quat)
        if num_Quat == 0:
            raise ValueError('No Quat found in given directory. Searched in dir: {} '.format(Quat_search_str))
        if num_Quat != num_rgb:
            raise ValueError('The number of pred Quat and rgb images do not match. Please check data,' +
                             'found {} pred Quat and {} rgb images in dirs:\n'.format(num_Quat,
                                                                                      num_rgb) +
                             'pred poses: {}\nrgb images: {}\n'.format(root_dir, root_dir))

        for ext in self._extension_gtmask:
            gtmask_search_str = os.path.join(root_dir, '*' + ext)
            gtmask_paths = sorted(glob.glob(gtmask_search_str))
            self._datalist_gtmask = self._datalist_gtmask + gtmask_paths
        num_gtmask = len(self._datalist_gtmask)
        if num_gtmask == 0:
            raise ValueError('No gtmask found in given directory. Searched in dir: {} '.format(gtmask_search_str))
        if num_gtmask != num_rgb:
            raise ValueError('The number of gtmask and rgb images do not match. Please check data,' +
                             'found {} gtmask and {} rgb images in dirs:\n'.format(num_gtmask,
                                                                                   num_rgb) +
                             'gtmask: {}\nrgb images: {}\n'.format(root_dir, root_dir))

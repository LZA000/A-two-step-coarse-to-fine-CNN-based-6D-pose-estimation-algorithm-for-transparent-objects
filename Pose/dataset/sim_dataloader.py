import os
import glob
import numpy as np
import OpenEXR
import Imath
import cv2
from scipy import interpolate

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
from imgaug import augmenters as iaa
from PIL import Image
import imgaug as ia

from utils.utils import quaternion_to_matrix2
from utils.ex_bbox import label2bbx
# from utils.rotation_lie import rotation_matrix_to_lie_algebra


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


class PoseDataset(Dataset):
    def __init__(self,
                 fx=446.31,
                 fy=446.31,
                 rgb_dir='',
                 transform=None,
                 input_only=None,
                 num_classes=5):
        super().__init__()
        self.rgb_dir = rgb_dir
        self.fx = fx
        self.fy = fy
        self.transform = transform
        self.input_only = input_only
        self.max_num_classes = num_classes

        self._datalist_rgb = []
        self._datalist_sim_depth = []
        self._datalist_output_depth = []
        self._datalist_syn_depth = []
        self._datalist_nocs = []
        self._datalist_mask = []
        self._datalist_meta = []

        self._extension_rgb = ['_color.png']
        self._extension_sim_depth = ['_simDepthImage.exr', '_depth_415.exr']  # The file extension of input images
        self._extension_syn_depth = ['_depth_120.exr', '_gt_depth.exr']
        self._extension_nocs = ['_coord.png']
        self._extension_mask = ['_mask.exr', '_mask.png']
        self._extension_meta = ['_meta.txt']

        self._create_lists_filenames(self.rgb_dir)

    def __len__(self):
        return len(self._datalist_rgb)

    def __getitem__(self, index):
        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        rgb_path = self._datalist_rgb[index]
        _rgb = Image.open(rgb_path).convert('RGB')
        _rgb = np.array(_rgb)

        sim_depth_path = self._datalist_sim_depth[index]
        _sim_depth = cv2.imread(sim_depth_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if len(_sim_depth.shape) == 3:
            _sim_depth = _sim_depth[:, :, 0]
        _sim_depth = _sim_depth[np.newaxis, ...]

        # Open mask images
        mask_path = self._datalist_mask[index]

        if mask_path.split('.')[-1] == 'exr':
            _mask = exr_loader(mask_path, ndim=1)
        else:
            _mask = Image.open(mask_path)
            _mask = np.array(_mask)

        # Open meta files
        meta_path = self._datalist_meta[index]
        _meta = load_meta(meta_path)

        if self.transform:
            det_tf = self.transform.to_deterministic()

            _sim_depth = _sim_depth.transpose((1, 2, 0))  # To Shape: (H, W, 1)
            # transform to xyz_img
            # img_h = _sim_depth.shape[0]  # img_h=240
            # img_w = _sim_depth.shape[1]  # img_w=320
            img_h = _mask.shape[0]  # img_h=480
            img_w = _mask.shape[1]  # img_w=640

            _sim_depth = det_tf.augment_image(_sim_depth,
                                              hooks=ia.HooksImages(activator=self._activator_masks))
            _sim_depth = _sim_depth.transpose((2, 0, 1))  # To Shape: (1, H, W)
            _sim_depth[_sim_depth <= 0] = 0.0
            _sim_depth = _sim_depth.squeeze(0)

            fx = self.fx
            fy = self.fy
            cx = img_w * 0.5 - 0.5
            cy = img_h * 0.5 - 0.5

            camera_params = {
                'fx': fx,
                'fy': fy,
                'cx': cx,
                'cy': cy,
                'yres': img_h,
                'xres': img_w,
            }

            # get image scale, (x_s, y_s)
            scale = (320 / img_w, 240 / img_h)
            camera_params['fx'] *= scale[0]
            camera_params['fy'] *= scale[1]
            camera_params['cx'] = 159.5  # 319.5
            camera_params['cy'] = 119.5  # 239.5
            camera_params['xres'] *= scale[0]
            camera_params['yres'] *= scale[1]

            _rgb = det_tf.augment_image(_rgb)

            _mask = det_tf.augment_image(_mask,
                                         hooks=ia.HooksImages(activator=self._activator_masks))
        _rgb_copy = _rgb.copy()
        _rgb_tensor = transforms.ToTensor()(_rgb_copy)
        _sim_depth_tensor = transforms.ToTensor()(_sim_depth)

        if mask_path.split('.')[-1] == 'exr':
            _mask = np.array(_mask * 255, dtype=np.int32)

        _mask_sem = np.full(_mask.shape, 0)  # , 0）
        RTs = np.zeros((self.max_num_classes - 1, 4, 4))
        Rs = np.zeros((3, 3))
        Ts = np.zeros((self.max_num_classes - 1, 3))
        quaternions = np.zeros((self.max_num_classes - 1, 4))
        for i in range(len(_meta)):
            _mask_sem[_mask == _meta[i]["index"]] = _meta[i]["label"] # 1
            RT = np.zeros((4, 4))
            if _meta[i]['index'] != -1 and _meta[i]['label'] != 0:
                quaternions[_meta[i]['label'] - 1] = _meta[i]['quaternion']
                RT[3, 3] = 1
                a = np.roll(_meta[i]['quaternion'], -1)
                RT[:3, :3] = quaternion_to_matrix2(np.roll(_meta[i]['quaternion'], -1))
                RT[:3, 3] = _meta[i]['translation']
                # RT[:3, 3] = _meta[i]['translation'] * 1000
                RTs[_meta[i]['label'] - 1] = RT
                Rs = RT[:3, :3]
                Ts[_meta[i]['label'] - 1] = RT[:3, 3]

        _RTs = torch.from_numpy(RTs)
        _Rs = torch.from_numpy(Rs)
        _Ts = torch.from_numpy((Ts))
        _quaternions = torch.from_numpy(quaternions)

        _mask_sem = _mask_sem[..., np.newaxis]

        _mask_sem_tensor = transforms.ToTensor()(_mask_sem)

        bbx = label2bbx(_mask_sem_tensor, self.max_num_classes)

        # sim_depth(1*H*W)
        sample = {'rgb': _rgb_tensor,
                  'depth': _sim_depth_tensor,
                  'mask': _mask_sem_tensor,
                  'R': _Rs,
                  'T': _Ts,
                  'RTs': _RTs,
                  'bbx': bbx,
                  'quaternion': _quaternions}

        return sample

    def _create_lists_filenames(self, rgb_dir):
        assert os.path.isdir(rgb_dir), 'Dataloader given rgbs directory that does not exist: "%s"' % (rgb_dir)
        for ext in self._extension_rgb:
            rgb_search_str = os.path.join(rgb_dir, '*/*' + ext)
            rgb_paths = sorted(glob.glob(rgb_search_str))
            self._datalist_rgb = self._datalist_rgb + rgb_paths
        num_rgb = len(self._datalist_rgb)
        if num_rgb == 0:
            raise ValueError('No RGBs found in given directory. Searched in dir: {} '.format(rgb_search_str))

        for ext in self._extension_sim_depth:
            sim_depth_search_str = os.path.join(rgb_dir, '*/*' + ext)
            sim_depth_paths = sorted(glob.glob(sim_depth_search_str))
            self._datalist_sim_depth = self._datalist_sim_depth + sim_depth_paths
        num_sim_depth = len(self._datalist_sim_depth)
        if num_sim_depth == 0:
            raise ValueError('No simulation depth images found in given directory. Searched in dir: {} '.format(
                sim_depth_search_str))
        if num_sim_depth != num_rgb:
            raise ValueError('The number of simulation depth images and rgb images do not match. Please check data,' +
                             'found {} simulation depth images and {} rgb images in dirs:\n'.format(num_sim_depth,
                                                                                                    num_rgb) +
                             'simulation depth images: {}\nrgb images: {}\n'.format(rgb_dir, rgb_dir))

        for ext in self._extension_sim_depth:
            output_depth_search_str = os.path.join(rgb_dir, '*/*' + ext)
            output_depth_paths = sorted(glob.glob(output_depth_search_str))
            self._datalist_output_depth = self._datalist_output_depth + output_depth_paths
        num_output_depth = len(self._datalist_output_depth)
        if num_output_depth == 0:
            raise ValueError(
                'No output depth images found in given directory. Searched in dir: {} '.format(sim_depth_search_str))
        if num_output_depth != num_rgb:
            raise ValueError('The number of output depth images and rgb images do not match. Please check data,' +
                             'found {} output depth images and {} rgb images in dirs:\n'.format(num_sim_depth,
                                                                                                num_rgb) +
                             'output depth images: {}\nrgb images: {}\n'.format(rgb_dir, rgb_dir))

        for ext in self._extension_syn_depth:
            syn_depth_search_str = os.path.join(rgb_dir, '*/*' + ext)
            syn_depth_paths = sorted(glob.glob(syn_depth_search_str))
            self._datalist_syn_depth = self._datalist_syn_depth + syn_depth_paths

        num_syn_depth = len(self._datalist_syn_depth)
        if num_syn_depth == 0:
            raise ValueError('No synthetic depth images found in given directory. Searched for {}'.format(syn_depth_search_str))
        if num_syn_depth != num_rgb:
            raise ValueError('The number of synthetic depth images and rgb images do not match. Please check data,' +
                                'found {} synthetic depth images and {} rgb images in dirs:\n'.format(num_syn_depth, num_rgb) +
                                'synthetic depth images: {}\nrgb images: {}\n'.format(rgb_dir, rgb_dir))

        for ext in self._extension_nocs:
            nocs_search_str = os.path.join(rgb_dir, '*/*' + ext)
            nocs_paths = sorted(glob.glob(nocs_search_str))
            self._datalist_nocs = self._datalist_nocs + nocs_paths
        num_nocs = len(self._datalist_nocs)
        if num_nocs == 0:
            raise ValueError('No nocs images found in given directory. Searched for {}'.format(nocs_search_str))
        if num_nocs != num_rgb:
            raise ValueError('The number of nocs images and rgb images do not match. Please check data,' +
                             'found {} nocs images and {} rgb images in dirs:\n'.format(num_nocs, num_rgb) +
                             'nocs images: {}\nrgb images: {}\n'.format(rgb_dir, rgb_dir))

        for ext in self._extension_mask:
            mask_search_str = os.path.join(rgb_dir, '*/*' + ext)
            mask_paths = sorted(glob.glob(mask_search_str))
            self._datalist_mask = self._datalist_mask + mask_paths

        num_mask = len(self._datalist_mask)
        if num_mask == 0:
            raise ValueError('No mask images found in given directory. Searched for {}'.format(mask_search_str))
        if num_mask != num_rgb:
            raise ValueError('The number of mask images and rgb images do not match. Please check data,' +
                                'found {} mask images and {} rgb images in dirs:\n'.format(num_mask, num_rgb) +
                                'mask images: {}\nrgb images: {}\n'.format(rgb_dir, rgb_dir))

        for ext in self._extension_meta:
            meta_search_str = os.path.join(rgb_dir, '*/*' + ext)
            meta_paths = sorted(glob.glob(meta_search_str))
            self._datalist_meta = self._datalist_meta + meta_paths
        num_meta = len(self._datalist_meta)
        if num_meta == 0:
            raise ValueError('No metas found in given directory. Searched for {}'.format(meta_search_str))
        if num_meta != num_rgb:
            raise ValueError('The number of metas and rgb images do not match. Please check data,' +
                             'found {} metas and {} rgb images in dirs:\n'.format(num_meta, num_rgb) +
                             'metas: {}\nrgb images: {}\n'.format(rgb_dir, rgb_dir))

    def _activator_masks(self, images, augmenter, parents, default):
        if self.input_only and augmenter.name in self.input_only:
            return False
        else:
            return default


if __name__ == '__main__':
    rgb_dir = '/home/zl/DepthSensorSimulator/rendered_output2'
    obj_dir = '/home/zl/DepthSensorSimulator/cad_model'
    db = PoseDataset(rgb_dir=rgb_dir)
    print(db)

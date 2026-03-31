import argparse
import csv
import errno
import glob
import io
import os
import shutil

from attrdict import AttrDict
import cv2
from PIL import Image
import h5py
import imageio
import imgaug as ia
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision import transforms
import yaml
from imgaug import augmenters as iaa
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from termcolor import colored
from tqdm import tqdm
import open3d as o3d

from network import PoseNet as pn
from dataset import black_dataloder as dataloader
from utils.utils import create_grid_image, parse_model, label_to_rgb
from utils.metrics import fast_iou, compute_model_diameter, compute_accuracy, adi, reproj, re, te
from render.projection2 import project_object_to_depth_image


save_result = True
dataset = "linemod"  # "linemod" or "sim"
###################### Load Config File #############################
parser = argparse.ArgumentParser(description='Run eval of outlines prediction model')
parser.add_argument('-c', '--configFile', required=True, help='Path to yaml config file', metavar='path/to/config.yaml')
args = parser.parse_args()

CONFIG_FILE_PATH = args.configFile
with open(CONFIG_FILE_PATH) as fd:
    config_yaml = yaml.safe_load(fd)
config = AttrDict(config_yaml)

print('Inference of Masks model. Loading checkpoint...')

###################### Load Checkpoint and its data #############################
if not os.path.isfile(config.eval.pathWeightsFile):
    raise ValueError('Invalid path to the given weights file in config. The file "{}" does not exist'.format(
        config.eval.pathWeightsFile))

# Read config file stored in the model checkpoint to re-use it's params
CHECKPOINT = torch.load(config.eval.pathWeightsFile, map_location='cpu')

# Create directory to save results
SUBDIR_RESULT = 'results'
results_root_dir = config.eval.resultsDir
runs = sorted(glob.glob(os.path.join(results_root_dir, 'exp-*')))
prev_run_id = int(runs[-1].split('-')[-1]) if runs else 0
results_dir = os.path.join(results_root_dir, 'exp-{:03d}'.format(prev_run_id))


if os.path.isdir(os.path.join(results_dir, SUBDIR_RESULT)):
    NUM_FILES_IN_EMPTY_FOLDER = 0
    if len(os.listdir(os.path.join(results_dir, SUBDIR_RESULT))) > NUM_FILES_IN_EMPTY_FOLDER:
        prev_run_id += 1
        results_dir = os.path.join(results_root_dir, 'exp-{:03d}'.format(prev_run_id))
        os.makedirs(results_dir)
else:
    os.makedirs(results_dir)

try:
    os.makedirs(os.path.join(results_dir, SUBDIR_RESULT))
except OSError as exc:
    if exc.errno != errno.EEXIST:
        raise
    pass

log_dir = results_dir
print(f'log_dir: {log_dir}')

shutil.copy2(CONFIG_FILE_PATH, os.path.join(results_dir, 'config.yaml'))
print('Saving results to folder: ' + colored('"{}"\n'.format(results_dir), 'blue'))


###################### DataLoader #############################
if dataset == "linemod":
    augs_test = iaa.Sequential([
        iaa.Resize({
            "height": config.eval.imgHeight,
            "width": config.eval.imgWidth
        }, interpolation='nearest'),
    ])

    db_test_list = []
    if config.eval.datasetsTest is not None:
        db = dataloader.PoseDataset(mode='train', num=500, add_noise=True,
                                    root=config.eval.datasetsTest,
                                    num_classes=config.eval.numClasses, refine=False,
                                    transform=augs_test)
        db_test_list.append(db)
    if db_test_list:
        db_test = torch.utils.data.ConcatDataset(db_test_list)

if db_test_list:
    assert (config.train.testBatchSize <= len(db_test)), \
        ('testBatchSize ({}) cannot be more than the ' +
         'number of images in test dataset: {}').format(config.train.testBatchSize, len(db_test))

    testLoader = DataLoader(db_test,
                            batch_size=config.train.testBatchSize,
                            shuffle=False,
                            num_workers=config.train.numWorkers,
                            drop_last=True)


###################### ModelBuilder #############################
if dataset == "linemod":
    fx = 605.5621337890625
    fy = 605.5621337890625
    cx = 320.8178405761719
    cy = 238.266845703125
    scale = (config.train.imgWidth / 640, config.train.imgHeight / 480)
    cam_intrinsic = np.array([[fx * scale[0], 0, cx * scale[0]],
                              [0, fy * scale[1], cy * scale[0]],
                              [0, 0, 1]])
elif dataset == "sim":
    fx = 892.62
    fy = 892.62
    cx = config.train.imgWidth * 0.5 - 0.5
    cy = config.train.imgHeight * 0.5 - 0.5
    scale = (config.train.imgWidth / 1280, config.train.imgHeight / 720)
    cam_intrinsic = np.array([[fx * scale[0], 0, cx],
                              [0, fy * scale[1], cy],
                              [0, 0, 1]])

model = pn.PoseNet(cam_intrinsic=cam_intrinsic, num_classes=config.eval.numClasses,
                   obj_dir=config.eval.datasetsTestObj,
                   input_size=(config.eval.imgHeight, config.eval.imgWidth))

model.load_state_dict(CHECKPOINT['model_state_dict'])

# Enable Multi-GPU training
if torch.cuda.device_count() > 1:
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    # dim = 0 [30, xxx] -> [10, ...], [10, ...], [10, ...] on 3 GPUs
    model = nn.DataParallel(model)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

### Run Validation and Test Set ###
print('\nInference - Masks of Transparent Objects')
print('-' * 50 + '\n')
print('Running inference on Test sets at:\n    {}\n'.format(config.eval.datasetsTest))
print('Results will be saved to:\n    {}\n'.format(config.eval.resultsDir))


###################### compute model diameter #############################
model_points = parse_model(cam_intrinsic=cam_intrinsic, resolution=(config.eval.imgHeight, config.eval.imgWidth),
                           obj_dir=config.eval.datasetsTestObj) * 1000
model_diameter = compute_model_diameter(model_points)

###################### test #############################
if db_test_list:
    print('\nTesting:')
    print('=' * 10)

    model.eval()

for ii, sample_batched in enumerate(tqdm(testLoader)):
    for item in sample_batched:
        sample_batched[item] = sample_batched[item].to(device)
    pose_dict, segmentation, pred_quaternion = model.forward(sample_batched)

    if save_result:
        img = sample_batched['rgb']
        img_tensor = img.detach().cpu()
        pred_segs = segmentation.detach().cpu()
        for iii, sample_batched in enumerate(img_tensor):
            if iii in pose_dict:

                img = sample_batched
                results_path = os.path.join(results_dir, SUBDIR_RESULT,
                                            '{:09d}-img.png'.format(ii * config.eval.batchSize + iii))
                numpy_image = img * 255
                numpy_image = numpy_image.numpy().transpose(1, 2, 0).astype(np.uint8)
                imageio.imwrite(results_path, numpy_image)

                pred_seg = pred_segs[iii]
                results_mask_path = os.path.join(results_dir, SUBDIR_RESULT,
                                            '{:09d}-mask.png'.format(ii * config.eval.batchSize + iii))
                imageio.imwrite(results_mask_path, (pred_seg.squeeze(0).numpy() * 255).astype(np.uint8))

                results_pred_pose_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                      '{:09d}-pred-pose'.format(ii * config.eval.batchSize + iii))
                results_render_img_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                       '{:09d}-render.png'.format(ii * config.eval.batchSize + iii))
                pred_pose = np.zeros((4, 4))
                for iiii in range(config.eval.numClasses - 1):
                    if iiii + 1 in pose_dict[iii] and np.any(pose_dict[iii][iiii + 1] != 0):
                        pred_pose = pose_dict[iii][iiii + 1]
                np.save(results_pred_pose_path, pred_pose)

                results_pred_quaternion_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                            '{:09d}-pred-quat'.
                                                            format(ii * config.eval.batchSize + iii))
                pred_quat = np.zeros((config.eval.numClasses - 1, 4))
                for iiii in range(config.eval.numClasses - 1):
                    if iiii + 1 in pred_quaternion[iii] and np.any(pred_quaternion[iii][iiii + 1] != 0):
                        pred_quat[iiii] = pred_quaternion[iii][iiii + 1]
                np.save(results_pred_quaternion_path, pred_quat)


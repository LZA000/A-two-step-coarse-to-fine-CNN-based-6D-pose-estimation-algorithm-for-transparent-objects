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
from dataset import linemod_dataloder as dataloader
from dataset import sim_dataloader
from utils.utils import create_grid_image, parse_model
from utils.metrics import fast_iou, compute_model_diameter, compute_accuracy, adi, reproj, re, te, re_ignore_z, compute_5cm5o, count_num
from render.projection2 import project_object_to_depth_image


save_result = False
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
        db = dataloader.PoseDataset(mode='test', num=500, add_noise=True,
                                    root=config.eval.datasetsTest,
                                    num_classes=config.eval.numClasses, refine=False,
                                    transform=augs_test)
        db_test_list.append(db)
    if db_test_list:
        db_test = torch.utils.data.ConcatDataset(db_test_list)
elif dataset == "sim":
    augs_test = iaa.Sequential([
        iaa.Resize({
            "height": config.eval.imgHeight,
            "width": config.eval.imgWidth
        }, interpolation='nearest'),
    ])

    db_test_list = []
    if config.eval.datasetsTest is not None:
        db = sim_dataloader.PoseDataset(rgb_dir=config.eval.datasetsTest,
                                        transform=augs_test,
                                        num_classes=config.eval.numClasses)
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
    fx = 446.31
    fy = 446.31
    cx = config.train.imgWidth * 0.5 - 0.5
    cy = config.train.imgHeight * 0.5 - 0.5
    scale = (config.train.imgWidth / 640, config.train.imgHeight / 480)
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
if dataset == "linemod":
    model_points = parse_model(cam_intrinsic=cam_intrinsic, resolution=(config.eval.imgHeight, config.eval.imgWidth),
                               obj_dir=config.eval.datasetsTestObj) * 1000
elif dataset == "sim":
    model_points = parse_model(cam_intrinsic=cam_intrinsic, resolution=(config.eval.imgHeight, config.eval.imgWidth),
                               obj_dir=config.eval.datasetsTestObj)
model_diameter = compute_model_diameter(model_points)

###################### test #############################
if db_test_list:
    print('\nTesting:')
    print('=' * 10)

    model.eval()

    running_loss_v = 0.0
    loss_centermaps_v = []
    loss_Rs_v = []

    iou1_total = []
    iou2_total = []
    iou3_total = []
    iou4_total = []
    iou5_total = []
    iou6_total = []
    add_s_1 = []
    add_s_2 = []
    add_s_3 = []
    add_s_4 = []
    add_s_5 = []
    add_s_all = []
    tes1 = []
    tes2 = []
    tes3 = []
    tes4 = []
    tes5 = []
    tes_all = []
    res1 = []
    res2 = []
    res3 = []
    res4 = []
    res5 = []
    res_all = []
    repr1 = []
    repr2 = []
    repr3 = []
    repr4 = []
    repr5 = []

for ii, sample_batched in enumerate(tqdm(testLoader)):
    for item in sample_batched:
        sample_batched[item] = sample_batched[item].to(device)
    pose_dict, segmentation, pred_quaternion = model.forward(sample_batched)

    gt_RTs = sample_batched['RTs'].float()
    for bat in range(segmentation.shape[0]):
        if bat in pose_dict:
            b_pose_dict = pose_dict[bat]
        for cls in range(1, config.eval.numClasses):
            if cls in b_pose_dict:
                pred_pose = b_pose_dict[cls]
                gt_pose = gt_RTs[bat][cls-1].detach().cpu().numpy()
                if cls in [1, 2, 3, 4, 5, 6]:
                    add_s = adi(R_est=pred_pose[:3, :3], t_est=pred_pose[:3, 3],
                                R_gt=gt_pose[:3, :3], t_gt=gt_pose[:3, 3], pts=model_points[cls - 1])
                    te_a = te(t_est=pred_pose[:3, 3], t_gt=gt_pose[:3, 3])
                    # re_a = re(R_est=pred_pose[:3, :3], R_gt=gt_pose[:3, :3])
                    re_a = re_ignore_z(R_est=pred_pose[:3, :3], R_gt=gt_pose[:3, :3])
                    reprs = reproj(K=cam_intrinsic, R_est=pred_pose[:3, :3], t_est=pred_pose[:3, 3],
                                   R_gt=gt_pose[:3, :3], t_gt=gt_pose[:3, 3], pts=model_points[cls - 1])

                    add_s_all.append(add_s)
                    tes_all.append(te_a)
                    res_all.append(re_a)

                    if cls == 1:
                        add_s_1.append(add_s)
                        tes1.append(te_a)
                        res1.append(re_a)
                        repr1.append(reprs)
                    if cls == 2:
                        add_s_2.append(add_s)
                        tes2.append(te_a)
                        res2.append(re_a)
                        repr2.append(reprs)
                    if cls == 3:
                        add_s_3.append(add_s)
                        tes3.append(te_a)
                        res3.append(re_a)
                        repr3.append(reprs)
                    if cls == 4:
                        add_s_4.append(add_s)
                        tes4.append(te_a)
                        res4.append(re_a)
                        repr4.append(reprs)
                    if cls == 5:
                        add_s_5.append(add_s)
                        tes5.append(te_a)
                        res5.append(re_a)
                        repr5.append(reprs)
    iou = fast_iou(segmentation.detach().cpu().numpy(),
                   sample_batched['mask'].squeeze(1).detach().cpu().numpy(), config.eval.numClasses)
    if iou[1] != 0:
        iou1_total.append(iou[1])
    if iou[2] != 0:
        iou2_total.append(iou[2])
    if iou[3] != 0:
        iou3_total.append(iou[3])
    if iou[4] != 0:
        iou4_total.append(iou[4])
    if iou[5] != 0:
        iou5_total.append(iou[5])

    if save_result:
        img = sample_batched['rgb']
        img_tensor = img.detach().cpu()
        gt_pose = sample_batched['RTs'].float()
        gt_pose = gt_pose.detach().cpu().numpy()
        # gt_quaternion = sample_batched['quaternion']
        # gt_quaternion = gt_quaternion.detach().cpu().numpy()
        gt_mask = sample_batched['mask'].squeeze(1)
        gt_mask = gt_mask.detach().cpu().numpy()
        gt_mask = gt_mask.astype(np.uint8)
        if dataset == "linemod":
            for iii, sample_batched in enumerate(img_tensor):
                if iii in pose_dict:
                    img = sample_batched
                    results_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                '{:09d}-img.png'.format(ii * config.eval.batchSize + iii))
                    numpy_image = img * 255
                    numpy_image = numpy_image.numpy().transpose(1, 2, 0).astype(np.uint8)
                    imageio.imwrite(results_path, numpy_image)

                    results_pred_pose_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                          '{:09d}-pred-pose'.format(ii * config.eval.batchSize + iii))
                    results_render_img_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                           '{:09d}-render.png'.format(ii * config.eval.batchSize + iii))
                    # results_trans_xyz_path = os.path.join(results_dir, SUBDIR_RESULT,
                    #                                       '{:09d}-point.pcd'.format(ii * config.eval.batchSize + iii))
                    # pred_pose = np.zeros((config.eval.numClasses-1, 4, 4))
                    # for iiii in range(config.eval.numClasses - 1):
                    #     if iiii + 1 in pose_dict[iii] and np.any(pose_dict[iii][iiii + 1] != 0):
                    #         pred_pose[iiii] = pose_dict[iii][iiii + 1]
                    pred_pose = np.zeros((4, 4))
                    gt_pose_s = np.zeros((4, 4))
                    for iiii in range(config.eval.numClasses - 1):
                        if iiii + 1 in pose_dict[iii] and np.any(pose_dict[iii][iiii + 1] != 0):
                            pred_pose = pose_dict[iii][iiii + 1]
                            gt_pose_s = gt_pose[iii][iiii]
                            # trans_points_xyz = (np.dot(pred_pose[:3, :3], model_points[iiii].T).T +
                            #                     pred_pose[:3, 3].reshape((1, 3)))
                            # pcd = o3d.geometry.PointCloud()
                            # pcd.points = o3d.utility.Vector3dVector(trans_points_xyz)
                            pred_depth_patch = project_object_to_depth_image(
                                object_points=model_points[iiii],
                                camera_matrix=cam_intrinsic,
                                rotation_matrix=pred_pose[:3, :3].astype(np.float64),
                                translation_vector=pred_pose[:3, 3].astype(np.float64),
                                image_size=(config.train.imgHeight,
                                            config.train.imgWidth))
                    render_img = pred_depth_patch.astype(np.uint16)

                    # o3d.io.write_point_cloud(results_trans_xyz_path, pcd)
                    # a = np.unique(render_img)
                    # imageio.imwrite(results_render_img_path, render_img)
                    cv2.imwrite(results_render_img_path, render_img)

                    np.save(results_pred_pose_path, pred_pose)

                    results_gt_pose_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                        '{:09d}-gt-pose'.format(ii * config.eval.batchSize + iii))
                    # np.save(results_gt_pose_path, gt_pose[iii])
                    np.save(results_gt_pose_path, gt_pose_s)

                    results_pred_quaternion_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                                '{:09d}-pred-quat'.
                                                                format(ii * config.eval.batchSize + iii))
                    pred_quat = np.zeros((config.eval.numClasses - 1, 4))
                    for iiii in range(config.eval.numClasses - 1):
                        if iiii + 1 in pred_quaternion[iii] and np.any(pred_quaternion[iii][iiii + 1] != 0):
                            pred_quat[iiii] = pred_quaternion[iii][iiii + 1]
                    np.save(results_pred_quaternion_path, pred_quat)
                    # results_gt_quaternion_path = os.path.join(results_dir, SUBDIR_RESULT,
                    #                                           '{:09d}-gt-quat'.format(ii * config.eval.batchSize + iii))
                    # np.save(results_gt_quaternion_path, gt_quaternion[iii])

                    img_gt_mask = gt_mask[iii]
                    # numpy_gt_mask = img_gt_mask * 255
                    results_gtmask_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                       '{:09d}-gt-mask.png'.format(ii * config.eval.batchSize + iii))
                    imageio.imwrite(results_gtmask_path, img_gt_mask)
        elif dataset == "sim":
            for iii, sample_batched in enumerate(img_tensor):
                if iii in pose_dict:
                    img = sample_batched
                    results_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                '{:09d}-img.png'.format(ii * config.eval.batchSize + iii))
                    numpy_image = img * 255
                    numpy_image = numpy_image.numpy().transpose(1, 2, 0).astype(np.uint8)
                    imageio.imwrite(results_path, numpy_image)

                    results_pred_pose_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                          '{:09d}-pred-pose'.format(ii * config.eval.batchSize + iii))
                    results_render_img_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                           '{:09d}-render.png'.format(ii * config.eval.batchSize + iii))

                    pred_pose = np.zeros((config.eval.numClasses - 1, 4, 4))
                    gt_pose_s = np.zeros((config.eval.numClasses - 1, 4, 4))
                    depth_images = []
                    for iiii in range(config.eval.numClasses - 1):
                        if iiii + 1 in pose_dict[iii] and np.any(pose_dict[iii][iiii + 1] != 0):
                            pred_pose[iiii] = pose_dict[iii][iiii + 1]
                            gt_pose_s[iiii] = gt_pose[iii][iiii]

                            pred_depth_patch = project_object_to_depth_image(
                                object_points=model_points[iiii],
                                camera_matrix=cam_intrinsic,
                                rotation_matrix=pred_pose[iiii, :3, :3].astype(np.float64),
                                translation_vector=pred_pose[iiii, :3, 3].astype(np.float64),
                                image_size=(config.train.imgHeight,
                                            config.train.imgWidth))
                            depth_images.append(pred_depth_patch)

                    merged_depth_image = np.zeros_like(depth_images[0])
                    for depth_image in depth_images:
                        merged_depth_image += depth_image

                    render_img = (merged_depth_image * 1000).astype(np.uint16)
                    cv2.imwrite(results_render_img_path, render_img)

                    np.save(results_pred_pose_path, pred_pose)

                    results_gt_pose_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                        '{:09d}-gt-pose'.format(ii * config.eval.batchSize + iii))
                    np.save(results_gt_pose_path, gt_pose_s)

                    results_pred_quaternion_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                                '{:09d}-pred-quat'.
                                                                format(ii * config.eval.batchSize + iii))

                    pred_quat = np.zeros((config.eval.numClasses - 1, 4))
                    for iiii in range(config.eval.numClasses - 1):
                        if iiii + 1 in pred_quaternion[iii] and np.any(pred_quaternion[iii][iiii + 1] != 0):
                            pred_quat[iiii] = pred_quaternion[iii][iiii + 1]
                    np.save(results_pred_quaternion_path, pred_quat)

                    img_gt_mask = gt_mask[iii]
                    results_gtmask_path = os.path.join(results_dir, SUBDIR_RESULT,
                                                       '{:09d}-gt-mask.png'.format(ii * config.eval.batchSize + iii))
                    imageio.imwrite(results_gtmask_path, img_gt_mask)

# acc1 = compute_accuracy(add_s_1, threshold=(0.1 * model_diameter[0]))
# acc2 = compute_accuracy(add_s_2, threshold=(0.1 * model_diameter[1]))
# acc3 = compute_accuracy(add_s_3, threshold=(0.1 * model_diameter[2]))
# acc4 = compute_accuracy(add_s_4, threshold=(0.1 * model_diameter[3]))
# acc5 = compute_accuracy(add_s_5, threshold=(0.1 * model_diameter[4]))

a = np.array([20])
acc1 = compute_accuracy(add_s_1, threshold=(a))
acc2 = compute_accuracy(add_s_2, threshold=(a))
acc3 = compute_accuracy(add_s_3, threshold=(a))
acc4 = compute_accuracy(add_s_4, threshold=(a))
acc5 = compute_accuracy(add_s_5, threshold=(a))

# b = np.array([5])
# repr_acc1 = compute_accuracy(repr1, threshold=(b))
# repr_acc2 = compute_accuracy(repr2, threshold=(b))
# repr_acc3 = compute_accuracy(repr3, threshold=(b))
# repr_acc4 = compute_accuracy(repr4, threshold=(b))
# repr_acc5 = compute_accuracy(repr5, threshold=(b))
#
# c = np.array([5])
# tr_acc1 = compute_5cm5o(tes1, res1, threshold=(c))
# tr_acc2 = compute_5cm5o(tes2, res2, threshold=(c))
# tr_acc3 = compute_5cm5o(tes3, res3, threshold=(c))
# tr_acc4 = compute_5cm5o(tes4, res4, threshold=(c))
# tr_acc5 = compute_5cm5o(tes5, res5, threshold=(c))
#
print('\ncup-acc: {:.4f}'.format(acc1))
print('\ncylinder-acc: {:.4f}'.format(acc2))
print('\ntest_tube-acc: {:.4f}'.format(acc3))
print('\ndish-acc: {:.4f}'.format(acc4))
print('\nbottle-acc: {:.4f}'.format(acc5))

print('\ncup_iou: {:.4f}'.format(np.nanmean(iou1_total)))
print('\ncylinder_iou: {:.4f}'.format(np.nanmean(iou2_total)))
print('\ntest_tube_iou: {:.4f}'.format(np.nanmean(iou3_total)))
print('\ndish_iou: {:.4f}'.format(np.nanmean(iou4_total)))
print('\nbottle_iou: {:.4f}'.format(np.nanmean(iou5_total)))
#
# #
# # # 打印重投影误差
# print('\ncup_reproj: {:.4f}'.format(repr_acc1))
# print('\ncylinder_reproj: {:.4f}'.format(repr_acc2))
# print('\ntest_tube_reproj: {:.4f}'.format(repr_acc3))
# print('\ndish_reproj: {:.4f}'.format(repr_acc4))
# print('\nbottle_reproj: {:.4f}'.format(repr_acc5))

# # 打印5cmm5o正确率
# print('\ncup_5cm5o: {:.4f}'.format(tr_acc1))
# print('\ncylinder_5cm5o: {:.4f}'.format(tr_acc2))
# print('\ntest_tube_5cm5o: {:.4f}'.format(tr_acc3))
# print('\ndish_5cm5o: {:.4f}'.format(tr_acc4))
# print('\nbottle_5cm5o: {:.4f}'.format(tr_acc5))

#####  ----------------------------------------------------------------  ####
accs1, accs2, accs3, accs4, accs5 = [], [], [], [], []
acc_all = []
a = np.arange(0, 10, 0.01)
for i in a:
    acc1 = compute_accuracy(add_s_1, threshold=(i))
    acc2 = compute_accuracy(add_s_2, threshold=(i))
    acc3 = compute_accuracy(add_s_3, threshold=(i))
    acc4 = compute_accuracy(add_s_4, threshold=(i))
    acc5 = compute_accuracy(add_s_5, threshold=(i))

    accs1.append(acc1)
    accs2.append(acc2)
    accs3.append(acc3)
    accs4.append(acc4)
    accs5.append(acc5)
    acc_all.append(compute_accuracy(add_s_all, threshold=(i)))

te_accs1, te_accs2, te_accs3, te_accs4, te_accs5 = [], [], [], [], []
te_all = []
d = np.arange(0, 11, 1)
for i in d:
    te_accs1.append(compute_accuracy(tes1, threshold=(i)))
    te_accs2.append(compute_accuracy(tes2, threshold=(i)))
    te_accs3.append(compute_accuracy(tes3, threshold=(i)))
    te_accs4.append(compute_accuracy(tes4, threshold=(i)))
    te_accs5.append(compute_accuracy(tes5, threshold=(i)))
    te_all.append(count_num(tes_all, threshold=(i)))

re_accs1,re_accs2, re_accs3, re_accs4, re_accs5 = [], [], [], [], []
re_all = []
d = np.arange(0, 190, 10)
for i in d:
    re_accs1.append(count_num(res1, threshold=(i)))
    re_accs2.append(count_num(res2, threshold=(i)))
    re_accs3.append(count_num(res3, threshold=(i)))
    re_accs4.append(count_num(res4, threshold=(i)))
    re_accs5.append(count_num(res5, threshold=(i)))
    re_all.append(count_num(res_all, threshold=(i)))

print('\nall-object-acc: {0}'.format(acc_all))
print('\ncup-acc: {0}'.format(accs1))
print('\ncylinder-acc: {0}'.format(accs2))
print('\ntest_tube-acc: {0}'.format(accs3))
print('\ndish-acc: {0}'.format(accs4))
print('\nbottle-acc: {0}'.format(accs5))

# 打印平移误差
print('\nall-object-te: {0}'.format(te_all))
# print('\ncup-te: {0}'.format(te_accs1))
# print('\ncylinder-te: {0}'.format(te_accs2))
# print('\ntest_tube-te: {0}'.format(te_accs3))
# print('\ndish-te: {0}'.format(te_accs4))
# print('\nbottle-te: {0}'.format(te_accs5))

# 打印旋转角误差
print('\nall-object-re: {0}'.format(re_all))
# print('\ncup-re: {0}'.format(re_accs1))
# print('\ncylinder-re: {0}'.format(re_accs1))
# print('\ntest_tube-re: {0}'.format(re_accs1))
# print('\ndish-re: {0}'.format(re_accs1))
# print('\nbottle-re: {0}'.format(re_accs1))

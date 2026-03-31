import argparse
import csv
import errno
import glob
import io
import os
import shutil

from attrdict import AttrDict
import cv2
import h5py
import imageio
import imgaug as ia
import numpy as np
import torch
import torch.nn as nn
import yaml
from imgaug import augmenters as iaa
from PIL import Image
from torch.utils.data import DataLoader
from torch.nn import functional as F
from torchvision.utils import make_grid
from torchvision import transforms
from termcolor import colored
from tqdm import tqdm

from utils.utils import parse_model, crop_img, quaternion_to_matrix, crop_img2
from utils.metrics import adi, compute_model_diameter, compute_accuracy, te, re, re_ignore_z, reproj, compute_5cm5o, count_num
from dataset import sim_refiner_dataloader as dataloader
from render.projection2 import project_object_to_depth_image
from refiner_net.refiner_model2_sim import Pose_Refiner


save_result = False
dataset = "sim"  # "linemod" or "sim"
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

##################### DataLoader #############################
augs_test = iaa.Sequential([
        iaa.Resize({
            "height": config.eval.imgHeight,
            "width": config.eval.imgWidth
        }, interpolation='nearest'),
    ])

db_test_list = []
if config.eval.datasetsTest is not None:
    db = dataloader.RenfinerDataset(root_dir=config.eval.datasetsTest,
                                    transform=augs_test)
    db_test_list.append(db)
if db_test_list:
    db_test = torch.utils.data.ConcatDataset(db_test_list)

if db_test_list:
    assert (config.eval.batchSize <= len(db_test)), \
        ('testBatchSize ({}) cannot be more than the ' +
         'number of images in test dataset: {}').format(config.eval.batchSize, len(db_test))

    testLoader = DataLoader(db_test,
                            batch_size=config.eval.batchSize,
                            shuffle=True,
                            num_workers=config.eval.numWorkers,
                            drop_last=True)


###################### Cam Intrinsic #############################
if dataset == "linemod":
    fx = 605.5621337890625
    fy = 605.5621337890625
    cx = 320.8178405761719
    cy = 238.266845703125
    scale = (config.eval.imgWidth / 640, config.eval.imgHeight / 480)
    cam_intrinsic = np.array([[fx * scale[0], 0, cx * scale[0]],
                              [0, fy * scale[1], cy * scale[0]],
                              [0, 0, 1]])
elif dataset == "sim":
    fx = 892.62
    fy = 892.62
    cx = config.eval.imgWidth * 0.5 - 0.5
    cy = config.eval.imgHeight * 0.5 - 0.5
    scale = (config.eval.imgWidth / 1280, config.eval.imgHeight / 720)
    cam_intrinsic = np.array([[fx * scale[0], 0, cx],
                              [0, fy * scale[1], cy],
                              [0, 0, 1]])

###################### compute model diameter #############################
model_points = parse_model(cam_intrinsic=cam_intrinsic, resolution=(config.eval.imgHeight, config.eval.imgWidth),
                           obj_dir=config.eval.datasetsTestObj)
model_diameter = compute_model_diameter(model_points)

model = Pose_Refiner()

model.load_state_dict(CHECKPOINT['model_state_dict'])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

model_points = torch.from_numpy(model_points).to(device)

###################### test #############################
if db_test_list:
    print('\nTesting:')
    print('=' * 10)

    model.eval()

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

    for iter_num, sample_batched in enumerate(tqdm(testLoader)):
        for item in sample_batched:
            sample_batched[item] = sample_batched[item].to(device)
        rgb = sample_batched['rgb']
        render_img = sample_batched['render'].repeat(1, 3, 1, 1)
        # render_img = torch.zeros_like(rgb).to(device)
        gtmask = sample_batched['gt_mask']
        predRTs = sample_batched['RTs'].to(torch.float32)
        gtRTs = sample_batched['gtRTs']
        predQuat = sample_batched['quaternion'].to(torch.float32)

        # crop_rgb, crop_render = crop_img2(img1=rgb[0], mask1=gtmask[0],
        #                                   img2=render_img[0].repeat(3, 1, 1),
        #                                   mask2=render_img[0].squeeze())
        xy, z, q = model.forward(rgb, render_img, predRTs, predQuat)
        t = torch.cat((xy, z), dim=2)

        # r = torch.zeros(q.size(0), config.train.numClasses - 1, 3, 3)
        # for idx, bbx in enumerate(range(q.size(0))):
        #     quaternion = q[idx]
        #     quaternion = F.normalize(quaternion, dim=0)
        #     r[idx] = quaternion_to_matrix(quaternion)
        # r = r.to(device)
        F.normalize(q, dim=-1)
        r = quaternion_to_matrix(q)

        for bat in range(gtmask.shape[0]):
            clss = torch.unique(gtmask[bat])[1:].detach().cpu().numpy()
            for cls in clss:
                add_s = adi(R_est=r[bat][cls-1].squeeze().detach().cpu().numpy(),
                            t_est=t[bat][cls-1].detach().cpu().numpy(),
                            R_gt=gtRTs[bat, cls-1, :3, :3].squeeze().detach().cpu().numpy(),
                            t_gt=gtRTs[bat, cls-1, :3, 3].squeeze().detach().cpu().numpy(),
                            pts=model_points[cls - 1].detach().cpu().numpy())
                te_a = te(t_est=t[bat][cls-1].detach().cpu().numpy(),
                          t_gt=gtRTs[bat, cls-1, :3, 3].squeeze().detach().cpu().numpy())
                # re_a = re(R_est=r[bat].detach().cpu().numpy(),
                #           R_gt=gtRTs[bat, :3, :3].squeeze().detach().cpu().numpy())
                re_a = re_ignore_z(R_est=r[bat][cls-1].detach().cpu().numpy(),
                                   R_gt=gtRTs[bat, cls-1, :3, :3].squeeze().detach().cpu().numpy())
                # reprs = reproj(K=cam_intrinsic, R_est=r[bat][cls-1].squeeze().detach().cpu().numpy(),
                #                t_est=t[bat][cls-1].detach().cpu().numpy(),
                #                R_gt=gtRTs[bat, cls-1, :3, :3].squeeze().detach().cpu().numpy(),
                #                t_gt=gtRTs[bat, cls-1, :3, 3].squeeze().detach().cpu().numpy(),
                #                pts=model_points[cls - 1].detach().cpu().numpy())
                reprs = 0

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
                    tes4.append(add_s)
                    res4.append(re_a)
                    repr4.append(reprs)
                if cls == 5:
                    add_s_5.append(add_s)
                    tes5.append(add_s)
                    res5.append(re_a)
                    repr5.append(reprs)


        # if save_result:
        #     img = rgb.detach().cpu()
        #     gt_pose = gtRTs.detach().cpu().numpy()
        #     pred_pose = iter_predRTs.detach().cpu().numpy()
        #     for iii, sample_batched in enumerate(img):
        #         img = sample_batched
        #         results_path = os.path.join(results_dir, SUBDIR_RESULT,
        #                                     '{:09d}-img.png'.format(iter_num * config.eval.batchSize + iii))
        #         numpy_image = img * 255
        #         numpy_image = numpy_image.numpy().transpose(1, 2, 0).astype(np.uint8)
        #         imageio.imwrite(results_path, numpy_image)
        #
        #         results_pred_pose_path = os.path.join(results_dir, SUBDIR_RESULT,
        #                                               '{:09d}-pred-pose'.format(iter_num * config.eval.batchSize + iii))
        #         np.save(results_pred_pose_path, pred_pose[iii])
        #
        #         results_gt_pose_path = os.path.join(results_dir, SUBDIR_RESULT,
        #                                             '{:09d}-gt-pose'.format(iter_num * config.eval.batchSize + iii))
        #         np.save(results_gt_pose_path, gt_pose[iii])

    # acc1 = compute_accuracy(add_s_1, threshold=(0.1 * model_diameter[0]))
    # acc2 = compute_accuracy(add_s_2, threshold=(0.1 * model_diameter[1]))
    # acc3 = compute_accuracy(add_s_3, threshold=(0.1 * model_diameter[2]))
    # acc4 = compute_accuracy(add_s_4, threshold=(0.1 * model_diameter[3]))
    # acc5 = compute_accuracy(add_s_5, threshold=(0.1 * model_diameter[4]))

    a = np.array([0.02])
    acc1 = compute_accuracy(add_s_1, threshold=(a))
    acc2 = compute_accuracy(add_s_2, threshold=(a))
    acc3 = compute_accuracy(add_s_3, threshold=(a))
    acc4 = compute_accuracy(add_s_4, threshold=(a))
    acc5 = compute_accuracy(add_s_5, threshold=(a))
    #
    # c = np.array([5])
    # tr_acc1 = compute_5cm5o(tes1, res1, threshold=(c))
    # tr_acc2 = compute_5cm5o(tes2, res2, threshold=(c))
    # tr_acc3 = compute_5cm5o(tes3, res3, threshold=(c))
    # tr_acc4 = compute_5cm5o(tes4, res4, threshold=(c))
    # tr_acc5 = compute_5cm5o(tes5, res5, threshold=(c))
    #
    print('\ncup-acc1: {:.4f}'.format(acc1))
    print('\ncylinder-acc1: {:.4f}'.format(acc2))
    print('\ntest_tube-acc1: {:.4f}'.format(acc3))
    print('\ndish-acc1: {:.4f}'.format(acc4))
    print('\nbottle-acc1: {:.4f}'.format(acc5))
    #
    # # 打印平移误差
    # print('\ncup_te: {:.4f}'.format(np.nanmean(tes1)))
    # print('\ncylinder_te: {:.4f}'.format(np.nanmean(tes2)))
    # print('\ntest_tube_te: {:.4f}'.format(np.nanmean(tes3)))
    # print('\ndish_te: {:.4f}'.format(np.nanmean(tes4)))
    # print('\nbottle_te: {:.4f}'.format(np.nanmean(tes5)))
    #
    # # 打印重投影误差
    # print('\ncup_reproj: {:.4f}'.format(np.nanmean(repr1)))
    # print('\ncylinder_reproj: {:.4f}'.format(np.nanmean(repr2)))
    # print('\ntest_tube_reproj: {:.4f}'.format(np.nanmean(repr3)))
    # print('\ndish_reproj: {:.4f}'.format(np.nanmean(repr4)))
    # print('\nbottle_reproj: {:.4f}'.format(np.nanmean(repr5)))
    #
    # # 打印5cm5o正确率
    # print('\ncup_5cm5o: {:.4f}'.format(tr_acc1))
    # print('\ncylinder_5cm5o: {:.4f}'.format(tr_acc2))
    # print('\ntest_tube_5cm5o: {:.4f}'.format(tr_acc3))
    # print('\ndish_5cm5o: {:.4f}'.format(tr_acc4))
    # print('\nbottle_5cm5o: {:.4f}'.format(tr_acc5))

    #####  ----------------------------------------------------------------  ####

    # 打印平移误差
    accs1, accs2, accs3, accs4, accs5 = [], [], [], [], []
    acc_all = []
    a = np.arange(0, 0.1, 0.0001)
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
    d = np.arange(0, 0.11, 0.01)
    for i in d:
        te_accs1.append(compute_accuracy(tes1, threshold=(i)))
        te_accs2.append(compute_accuracy(tes2, threshold=(i)))
        te_accs3.append(compute_accuracy(tes3, threshold=(i)))
        te_accs4.append(compute_accuracy(tes4, threshold=(i)))
        te_accs5.append(compute_accuracy(tes5, threshold=(i)))
        te_all.append(count_num(tes_all, threshold=(i)))

    re_accs1, re_accs2, re_accs3, re_accs4, re_accs5 = [], [], [], [], []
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

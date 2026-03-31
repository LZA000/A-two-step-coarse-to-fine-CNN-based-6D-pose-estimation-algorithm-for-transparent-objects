import os
import glob
import io
import shutil
import argparse

import random
from tqdm import tqdm
from tensorboardX import SummaryWriter
from termcolor import colored
import oyaml
from attrdict import AttrDict
import numpy as np
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from torch.nn import functional as F
import imgaug as ia
from imgaug import augmenters as iaa

from refiner_net import refiner_model2_sim as refiner_model2
from dataset import sim_refiner_dataloader as dataloader
from utils.utils import parse_model, quaternion_to_matrix, crop_img2, matrix2quaternion
from utils.metrics import compute_model_diameter, compute_accuracy, adi, add
from utils.loss import (loss_Rotation, SymmetricLoss, loss_Rotation_with_cylindrical_symmetry, loss_rotation_ignore_z,
                        SymmetricLoss_Batch, QuaternionLoss)


###################### Load Config File #############################
parser = argparse.ArgumentParser(description='Run training of outlines prediction model')
parser.add_argument('-c', '--configFile', required=True, help='Path to config yaml file', metavar='path/to/config')
args = parser.parse_args()

CONFIG_FILE_PATH = args.configFile
with open(CONFIG_FILE_PATH) as fd:
    config_yaml = oyaml.safe_load(fd)  # Returns an ordered dict. Used for printing

config = AttrDict(config_yaml)
print(colored('Config being used for training:\n{}\n\n'.format(oyaml.dump(config_yaml)), 'green'))


###################### Logs (TensorBoard)  #############################
# Create a new directory to save logs
runs = sorted(glob.glob(os.path.join(config.train.logsDir, 'exp-*')))
prev_run_id = int(runs[-1].split('-')[-1]) if runs else 0
MODEL_LOG_DIR = os.path.join(config.train.logsDir, 'exp-{:03d}'.format(prev_run_id + 1))
CHECKPOINT_DIR = os.path.join(MODEL_LOG_DIR, 'checkpoints')
os.makedirs(CHECKPOINT_DIR)
print('Saving logs to folder: ' + colored('"{}"'.format(MODEL_LOG_DIR), 'blue'))

# Save a copy of config file in the logs
shutil.copy(CONFIG_FILE_PATH, os.path.join(MODEL_LOG_DIR, 'config.yaml'))

# Create a tensorboard object and Write config to tensorboard
writer = SummaryWriter(MODEL_LOG_DIR, comment='create-graph')

string_out = io.StringIO()
oyaml.dump(config_yaml, string_out, default_flow_style=False)
config_str = string_out.getvalue().split('\n')
string = ''
for line in config_str:
    string = string + '    ' + line + '\n\r'
writer.add_text('Config', string, global_step=None)


##################### DataLoader #############################
# Train Dataset - Create a dataset object for each dataset in our list, Concatenate datasets, select subset for training
augs_train = iaa.Sequential([
    iaa.Resize({
        "height": config.train.imgHeight,
        "width": config.train.imgWidth
    }, interpolation='nearest'),
])

input_only = [
    "simplex-blend", "add", "mul", "hue", "sat", "norm", "gray", "motion-blur", "gaus-blur", "add-element",
    "mul-element", "guas-noise", "lap-noise", "dropout", "cdropout", "cdropout_black"
]

# train Dataset
db_train_list = []
if config.train.datasetsTrain is not None:
    db = dataloader.RenfinerDataset(root_dir=config.train.datasetsTrain,
                                    transform=augs_train)
    db_train_list.append(db)
db_train = torch.utils.data.ConcatDataset(db_train_list)

# Test Dataset
augs_test = iaa.Sequential([
    iaa.Resize({
        "height": config.train.imgHeight,
        "width": config.train.imgWidth
    }, interpolation='nearest'),
])

db_test_list = []
if config.train.datasetsVal is not None:

    db = dataloader.RenfinerDataset(root_dir=config.train.datasetsVal,
                                    transform=augs_test)
    db_test_list.append(db)
if db_test_list:
    db_test = torch.utils.data.ConcatDataset(db_test_list)

# Create dataloaders
# NOTE: Calculation of statistics like epoch_loss depend on the param drop_last being True. They calculate total num
#       of images as num of batches * batchSize, which is true only when drop_last=True.
assert (config.train.batchSize <= len(db_train)), \
    ('batchSize ({}) cannot be more than ' +
     'the number of images in training dataset ({})').format(config.train.batchSize, len(db_train))

trainLoader = DataLoader(db_train,
                         batch_size=config.train.batchSize,
                         shuffle=True,
                         num_workers=config.train.numWorkers,
                         drop_last=True,
                         pin_memory=True)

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
fx = 446.31
fy = 446.31
cx = config.train.imgWidth * 0.5 - 0.5
cy = config.train.imgHeight * 0.5 - 0.5
scale = (config.train.imgWidth / 640, config.train.imgHeight / 480)
cam_intrinsic = np.array([[fx * scale[0], 0, cx],
                          [0, fy * scale[1], cy],
                          [0, 0, 1]])

model = refiner_model2.Pose_Refiner(num_classes=config.train.numClasses)
s_loss = SymmetricLoss_Batch()
q_loss = QuaternionLoss()

if config.train.continueTraining:
    print('Transfer Learning enabled. Model State to be loaded from a prev checkpoint...')
    if not os.path.isfile(config.train.pathPrevCheckpoint):
        raise ValueError('Invalid path to the given weights file for transfer learning.\
                The file {} does not exist'.format(config.train.pathPrevCheckpoint))

    CHECKPOINT = torch.load(config.train.pathPrevCheckpoint, map_location='cpu')

    if 'model_state_dict' in CHECKPOINT:
        # Newer weights file with various dicts
        print(colored('Continuing training from checkpoint...Loaded data from checkpoint:', 'green'))
        # print('Config Used to train Checkpoint:\n', oyaml.dump(CHECKPOINT['config']), '\n')
        # print('From Checkpoint: Last Epoch Loss:', CHECKPOINT['epoch_loss'], '\n\n')

        model.load_state_dict(CHECKPOINT['model_state_dict'])
    elif 'state_dict' in CHECKPOINT:
        # original author deeplab checkpoint
        CHECKPOINT['state_dict'].pop('decoder.last_conv.8.weight')
        CHECKPOINT['state_dict'].pop('decoder.last_conv.8.bias')
        model.load_state_dict(CHECKPOINT['state_dict'], strict=False)  #'model_state_dict'
    else:
        # Old checkpoint containing only model's state_dict()
        model.load_state_dict(CHECKPOINT)

# Enable Multi-GPU training
if torch.cuda.device_count() > 1:
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    # dim = 0 [30, xxx] -> [10, ...], [10, ...], [10, ...] on 3 GPUs
    model = nn.DataParallel(model)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)


###################### Setup Optimizer #############################
optimizer = torch.optim.Adam(model.parameters(),
                             lr=config.train.optimAdam.learningRate,
                             weight_decay=config.train.optimAdam.weightDecay)

lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                               step_size=config.train.lrSchedulerStep.step_size,
                                               gamma=config.train.lrSchedulerStep.gamma)

###################### compute model diameter #############################
model_points = parse_model(cam_intrinsic=cam_intrinsic, resolution=(config.train.imgHeight, config.train.imgWidth),
                           obj_dir=config.train.datasetsTrainObj)
model_diameter = compute_model_diameter(model_points)

###################### Train Model #############################
total_iter_num = 0
START_EPOCH = 0
END_EPOCH = config.train.numEpochs

if (config.train.continueTraining and config.train.loadEpochNumberFromCheckpoint):
    if 'model_state_dict' in CHECKPOINT:
        # TODO: remove this second check for 'model_state_dict' soon. Kept for ensuring backcompatibility
        total_iter_num = CHECKPOINT['total_iter_num'] + 1
        START_EPOCH = CHECKPOINT['epoch'] + 1
        END_EPOCH = CHECKPOINT['epoch'] + config.train.numEpochs
    else:
        print(
            colored(
                'Could not load epoch and total iter nums from checkpoint, they do not exist in checkpoint.\
                       Starting from epoch num 0', 'red'))

for epoch in range(START_EPOCH, END_EPOCH):
    print('\n\nEpoch {}/{}'.format(epoch, END_EPOCH - 1))
    print('-' * 30)

    # Log the current Epoch Number
    writer.add_scalar('data/Epoch Number', epoch, total_iter_num)

    ###################### Training Cycle #############################
    print('Train:')
    print('=' * 10)

    optimizer.step()
    lr_scheduler.step()

    model.train()

    running_loss = 0.0
    loss_centermaps = []
    loss_Rs = []

    add_s_1 = []
    add_s_2 = []
    add_s_3 = []
    add_s_4 = []
    add_s_5 = []

    for iter_num, batch in enumerate(tqdm(trainLoader)):
        total_iter_num += 1
        for item in batch:
            batch[item] = batch[item].to(device)
        sample = batch
        rgb = sample['rgb']
        # render_img = torch.zeros_like(rgb).to(device)
        render_img = sample['render'].repeat(1, 3, 1, 1)
        gtmask = sample['gt_mask']
        predRTs = sample['RTs'].to(torch.float32)
        gtRTs = sample['gtRTs']
        gtQuat = torch.zeros(gtRTs.size(0), gtRTs.size(1), 4)
        for i in range(gtRTs.size(0)):
            for ii in range(gtRTs.size(1)):
                gtQuat[i][ii] = matrix2quaternion(gtRTs[i][ii])
        gtQuat = gtQuat.to(device)
        predQuat = sample['quaternion'].to(torch.float32)
        optimizer.zero_grad()
        torch.set_grad_enabled(True)
        xy, z, q = model.forward(rgb, render_img, predRTs, predQuat)
        t = torch.cat((xy, z), dim=-1)

        # r = torch.zeros(q.size(0), config.train.numClasses - 1, 3, 3)
        # for idx, bbx in enumerate(range(q.size(0))):
        #     quaternion = q[idx]
        #     # quaternion = F.normalize(quaternion, dim=0)
        #     r[idx] = quaternion_to_matrix(quaternion)
        # r = r.to(device)
        F.normalize(q, dim=-1)
        r = quaternion_to_matrix(q)
        # loss_R = s_loss(r, sample['gtRTs'][:, :, :3, :3].float())
        # loss_R = loss_rotation_ignore_z(r, sample['gtRTs'][:, :, :3, :3].float())
        loss_R = q_loss(q, gtQuat)
        loss_centermap = F.l1_loss(t, sample['gtRTs'][:, :, :3, 3].float())
        # loss_centermap = F.mse_loss(t, sample['gtRTs'][:, :, :3, 3].float())
        total_loss = loss_R + loss_centermap

        for bat in range(gtmask.shape[0]):
            clss = torch.unique(gtmask[bat])[1:].detach().cpu().numpy()
            for cls in clss:
                add_s = adi(R_est=r[bat][cls - 1].squeeze().detach().cpu().numpy(),
                            t_est=t[bat][cls - 1].detach().cpu().numpy(),
                            R_gt=gtRTs[bat, cls - 1, :3, :3].squeeze().detach().cpu().numpy(),
                            t_gt=gtRTs[bat, cls - 1, :3, 3].squeeze().detach().cpu().numpy(),
                            pts=model_points[cls - 1])
                if cls == 1:
                    add_s_1.append(add_s)
                if cls == 2:
                    add_s_2.append(add_s)
                if cls == 3:
                    add_s_3.append(add_s)
                if cls == 4:
                    add_s_4.append(add_s)
                if cls == 5:
                    add_s_5.append(add_s)

        loss_centermaps.append(loss_centermap.detach().cpu().numpy())
        if isinstance(loss_R, torch.Tensor):
            loss_Rs.append(loss_R.detach().cpu().numpy())

        total_loss.backward()
        optimizer.step()

        running_loss += total_loss.item()

    epoch_loss = running_loss / (len(trainLoader))
    writer.add_scalar('data/Train Epoch Loss', epoch_loss, total_iter_num)
    print('\nTrain Epoch Loss: {:.4f}'.format(epoch_loss))

    centermap_loss = np.nanmean(loss_centermaps)
    writer.add_scalar('data/Train Centermap Loss', centermap_loss, total_iter_num)
    print('\nTrain Centermap Loss: {:.4f}'.format(centermap_loss))
    R_loss = np.nanmean(loss_Rs)
    writer.add_scalar('data/Train R Loss', R_loss, total_iter_num)
    print('\nTrain R Loss: {:.4f}'.format(R_loss))

    # Save the model checkpoint every N epochs
    if (epoch % config.train.saveModelInterval) == 0:
        filename = os.path.join(CHECKPOINT_DIR, 'checkpoint-epoch-{:04d}.pth'.format(epoch))
        if torch.cuda.device_count() > 1:
            model_params = model.module.state_dict()  # Saving nn.DataParallel model
        else:
            model_params = model.state_dict()

        torch.save(
            {
                'model_state_dict': model_params,
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'total_iter_num': total_iter_num,
                'epoch_loss': epoch_loss,
                'config': config_yaml
            }, filename)
    acc1 = compute_accuracy(add_s_1, threshold=(0.1 * model_diameter[0]))
    acc2 = compute_accuracy(add_s_2, threshold=(0.1 * model_diameter[1]))
    acc3 = compute_accuracy(add_s_3, threshold=(0.1 * model_diameter[2]))
    acc4 = compute_accuracy(add_s_4, threshold=(0.1 * model_diameter[3]))
    acc5 = compute_accuracy(add_s_5, threshold=(0.1 * model_diameter[4]))

    print('\ncup-acc1: {:.4f}'.format(acc1))
    print('\ncylinder-acc1: {:.4f}'.format(acc2))
    print('\ntest_tube-acc1: {:.4f}'.format(acc3))
    print('\ndish-acc1: {:.4f}'.format(acc4))
    print('\nbottle-acc1: {:.4f}'.format(acc5))

    ###################### Test Cycle #############################
    if db_test_list:
        print('\nTesting:')
        print('=' * 10)

        model.eval()

        running_loss = 0.0
        loss_centermaps = []
        loss_Rs = []

        add_s_1 = []
        add_s_2 = []
        add_s_3 = []
        add_s_4 = []
        add_s_5 = []

        for iter_num, sample_batched in enumerate(tqdm(testLoader)):
            for item in sample_batched:
                sample_batched[item] = sample_batched[item].to(device)
            rgb = sample_batched['rgb']
            render_img = sample_batched['render'].repeat(1, 3, 1, 1)
            # render_img = torch.zeros_like(rgb).to(device)
            gtmask = sample_batched['gt_mask']
            predRTs = sample_batched['RTs'].to(torch.float32)
            gtRTs = sample_batched['gtRTs']
            gtQuat = torch.zeros(gtRTs.size(0), gtRTs.size(1), 4)
            for i in range(gtRTs.size(0)):
                for ii in range(gtRTs.size(1)):
                    gtQuat[i][ii] = matrix2quaternion(gtRTs[i][ii])
            gtQuat = gtQuat.to(device)
            predQuat = sample_batched['quaternion'].to(torch.float32)

            xy, z, q = model.forward(rgb, render_img, predRTs, predQuat)
            t = torch.cat((xy, z), dim=2)

            # r = torch.zeros(q.size(0), config.train.numClasses - 1, 3, 3)
            # for idx, bbx in enumerate(range(q.size(0))):
            #     quaternion = q[idx]
            #     # quaternion = F.normalize(quaternion, dim=0)
            #     r[idx] = quaternion_to_matrix(quaternion)
            # r = r.to(device)
            F.normalize(q, dim=-1)
            r = quaternion_to_matrix(q)
            # loss_R = s_loss(r, sample_batched['gtRTs'][:, :, :3, :3].float())
            # loss_R = loss_rotation_ignore_z(r, sample_batched['gtRTs'][:, :, :3, :3].float())
            loss_R = q_loss(q, gtQuat)
            loss_centermap = F.l1_loss(t, sample_batched['gtRTs'][:, :, :3, 3].float())
            total_loss = loss_R + loss_centermap
            loss_centermaps.append(loss_centermap.detach().cpu().numpy())
            if isinstance(loss_R, torch.Tensor):
                loss_Rs.append(loss_R.detach().cpu().numpy())
            running_loss += total_loss.item()

            for bat in range(gtmask.shape[0]):
                clss = torch.unique(gtmask[bat])[1:].detach().cpu().numpy()
                for cls in clss:
                    add_s = adi(R_est=r[bat][cls-1].squeeze().detach().cpu().numpy(),
                                t_est=t[bat][cls-1].detach().cpu().numpy(),
                                R_gt=gtRTs[bat, cls-1, :3, :3].squeeze().detach().cpu().numpy(),
                                t_gt=gtRTs[bat, cls-1, :3, 3].squeeze().detach().cpu().numpy(),
                                pts=model_points[cls - 1])
                    if cls == 1:
                        add_s_1.append(add_s)
                    if cls == 2:
                        add_s_2.append(add_s)
                    if cls == 3:
                        add_s_3.append(add_s)
                    if cls == 4:
                        add_s_4.append(add_s)
                    if cls == 5:
                        add_s_5.append(add_s)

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

        writer.add_scalar('data/Test cup ACC', acc1, total_iter_num)
        writer.add_scalar('data/Test cylinder ACC', acc2, total_iter_num)
        writer.add_scalar('data/Test test_tube ACC', acc3, total_iter_num)
        writer.add_scalar('data/Test dish ACC', acc4, total_iter_num)
        writer.add_scalar('data/Test bottle ACC', acc5, total_iter_num)

        print('\ncup-acc1: {:.4f}'.format(acc1))
        print('\ncylinder-acc1: {:.4f}'.format(acc2))
        print('\ntest_tube-acc1: {:.4f}'.format(acc3))
        print('\ndish-acc1: {:.4f}'.format(acc4))
        print('\nbottle-acc1: {:.4f}'.format(acc5))

        # loss
        epoch_loss = running_loss / (len(testLoader))
        writer.add_scalar('data/Test Epoch Loss', epoch_loss, total_iter_num)
        print('\nTest Epoch Loss: {:.4f}'.format(epoch_loss))
        centermap_loss = np.nanmean(loss_centermaps)
        writer.add_scalar('data/Test Centermap Loss', centermap_loss, total_iter_num)
        print('\nTest Centermap Loss: {:.4f}'.format(centermap_loss))
        R_loss = np.nanmean(loss_Rs)
        writer.add_scalar('data/Test R Loss', R_loss, total_iter_num)
        print('\nTest R Loss: {:.4f}'.format(R_loss))

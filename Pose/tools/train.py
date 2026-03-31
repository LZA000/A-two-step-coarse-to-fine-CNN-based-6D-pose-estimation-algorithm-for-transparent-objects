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

from network import PoseNet as pn
from dataset import linemod_dataloder as dataloader
from dataset import sim_dataloader
from utils.utils import create_grid_image, parse_model
from utils.metrics import fast_iou, compute_model_diameter, compute_accuracy, adi


dataset = "linemod"  # "linemod" or "sim"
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
if dataset == "linemod":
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
        db = dataloader.PoseDataset(mode='train', num=500, add_noise=True,
                                    root=config.train.datasetsTrain,
                                    num_classes=config.train.numClasses, refine=False,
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
        db = dataloader.PoseDataset(mode='test', num=500, add_noise=True,
                                    root=config.train.datasetsTrain,
                                    num_classes=config.train.numClasses, refine=False,
                                    transform=augs_test)
        db_test_list.append(db)
    if db_test_list:
        db_test = torch.utils.data.ConcatDataset(db_test_list)
elif dataset == "sim":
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

    db_train_list = []
    if config.train.datasetsTrain is not None:
        db = sim_dataloader.PoseDataset(rgb_dir=config.train.datasetsTrain,
                                        transform=augs_train,
                                        num_classes=config.train.numClasses)
        # train_size = int(config.train.percentageDataForTraining * len(db))
        # db = torch.utils.data.Subset(db, range(train_size))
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
        db = sim_dataloader.PoseDataset(rgb_dir=config.train.datasetsVal,
                                        transform=augs_train,
                                        num_classes=config.train.numClasses)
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
                            shuffle=True,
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

model = pn.PoseNet(cam_intrinsic=cam_intrinsic, num_classes=config.train.numClasses,
                   obj_dir=config.train.datasetsTrainObj,
                   input_size=(config.train.imgHeight, config.train.imgWidth))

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
model_points = parse_model(cam_intrinsic=cam_intrinsic, resolution=(config.eval.imgHeight, config.eval.imgWidth),
                           obj_dir=config.eval.datasetsTestObj) * 1000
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
    loss_segmentation = 0.0
    loss_centermaps = []
    loss_Rs = []
    iou1_total = []
    iou2_total = []
    iou3_total = []
    iou4_total = []
    iou5_total = []
    for iter_num, batch in enumerate(tqdm(trainLoader)):
        total_iter_num += 1
        for item in batch:
            batch[item] = batch[item].to(device)
        sample = batch
        optimizer.zero_grad()
        torch.set_grad_enabled(True)
        loss_dict, probability = model.forward(sample)
        loss_segmentation = loss_dict["loss_segmentation"]
        loss_centermap = loss_dict["loss_centermap"]
        loss_R = loss_dict["loss_R"]
        predictions = torch.max(probability, dim=1)[1]
        iou = fast_iou(predictions.detach().cpu().numpy(),
                       sample['mask'].squeeze(1).detach().cpu().numpy(),
                       config.train.numClasses)
        iou1_total.append(iou[1])
        iou2_total.append(iou[2])
        iou3_total.append(iou[3])
        iou4_total.append(iou[4])
        iou5_total.append(iou[5])

        loss_centermaps.append(loss_centermap.detach().cpu().numpy())
        if isinstance(loss_R, torch.Tensor):
            loss_Rs.append(loss_R.detach().cpu().numpy())

        total_loss = 0
        for loss in loss_dict:
            total_loss += loss_dict[loss]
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

    print('\ncup_iou: {:.4f}'.format(np.nanmean(iou1_total)))
    print('\ncylinder_iou: {:.4f}'.format(np.nanmean(iou2_total)))
    print('\ntest_tube_iou: {:.4f}'.format(np.nanmean(iou3_total)))
    print('\ndish_iou: {:.4f}'.format(np.nanmean(iou4_total)))
    print('\nbottle_iou: {:.4f}'.format(np.nanmean(iou5_total)))

    if (epoch % config.train.saveImageInterval) == 0:
        grid_image = create_grid_image(sample['rgb'].detach().cpu(),
                                       probability.detach().cpu(),
                                       sample['mask'].detach().cpu(),
                                       max_num_images_to_save=15)
        writer.add_image('Train', grid_image, total_iter_num)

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

    if epoch >= 3:
        ###################### Test Cycle #############################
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
            add_s_1 = []
            add_s_2 = []
            add_s_3 = []
            add_s_4 = []
            add_s_5 = []

            for iter_num, sample_batched in enumerate(tqdm(testLoader)):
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
                                gt_pose = gt_RTs[bat][cls - 1].detach().cpu().numpy()
                                if cls in [1, 2, 3, 4, 5, 6]:
                                    add_s = adi(R_est=pred_pose[:3, :3], t_est=pred_pose[:3, 3],
                                                R_gt=gt_pose[:3, :3], t_gt=gt_pose[:3, 3], pts=model_points[cls - 1])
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
                iou = fast_iou(segmentation.detach().cpu().numpy(),
                               sample_batched['mask'].squeeze(1).detach().cpu().numpy(), config.train.numClasses)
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
            acc1 = compute_accuracy(add_s_1, threshold=(0.1 * model_diameter[0]))
            acc2 = compute_accuracy(add_s_2, threshold=(0.1 * model_diameter[1]))
            acc3 = compute_accuracy(add_s_3, threshold=(0.1 * model_diameter[2]))
            acc4 = compute_accuracy(add_s_4, threshold=(0.1 * model_diameter[3]))
            acc5 = compute_accuracy(add_s_4, threshold=(0.1 * model_diameter[4]))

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

            print('\ncup_iou: {:.4f}'.format(np.nanmean(iou1_total)))
            print('\ncylinder_iou: {:.4f}'.format(np.nanmean(iou2_total)))
            print('\ntest_tube_iou: {:.4f}'.format(np.nanmean(iou3_total)))
            print('\ndish_iou: {:.4f}'.format(np.nanmean(iou4_total)))
            print('\nbottle_iou: {:.4f}'.format(np.nanmean(iou5_total)))

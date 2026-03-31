import torch
import numpy as np

from network.PoseNet import _LABEL2MASK_THRESHOL


def label2bbx(label, num_classes):
    bbx = []
    # bbx = np.zeros((num_classes, 4))
    c, H, W = label.shape
    device = label.device
    label_repeat = label.view(1, H, W).repeat(num_classes, 1, 1).to(device)
    a = np.unique(label_repeat)
    label_target = torch.linspace(0, num_classes - 1,
                                  num_classes).view(-1, 1, 1).repeat(1, H, W).to(device)
    mask = (label_repeat == label_target)

    for cls_id in range(mask.shape[0]):
        if cls_id != 0:
            y, x = torch.where(mask[cls_id] != 0)
            if y.numel() >= _LABEL2MASK_THRESHOL:
                bbx.append([torch.min(x).item(), torch.min(y).item(),
                            torch.max(x).item(), torch.max(y).item(),
                            cls_id])
    if len(bbx) != (num_classes - 1):
        for i in range(num_classes - 1 - len(bbx)):
            bbx.append([0, 0, 0, 0, 0])
    bbx = torch.tensor(bbx).to(device)
    return bbx


def getGTbbx(objs_id, bbox):
    gt_bbx = []
    objs_id = objs_id
    device = objs_id.device
    bbxes = bbox
    for batch_id in range(bbxes.shape[0]):
        for idx, obj_id in enumerate(objs_id[batch_id]):
            if obj_id.item() != 0:
                bbx = bbxes[batch_id][idx]
                gt_bbx.append([batch_id, bbx[0].item(), bbx[1].item(),
                               bbx[0].item() + bbx[2].item(), bbx[1].item() + bbx[3].item(), obj_id.item()])
    return torch.tensor(gt_bbx).to(device=device, dtype=torch.int16)

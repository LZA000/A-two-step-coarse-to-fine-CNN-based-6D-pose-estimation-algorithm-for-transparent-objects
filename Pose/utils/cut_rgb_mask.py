import numpy as np
from PIL import Image
import OpenEXR
import Imath
import cv2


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


# rgb_path = "/home/zl/0001_color.png"
# mask_path = "/home/zl/0001_mask.exr"
# meta_path = '/home/zl/0001_meta.txt'

# rgb = cv2.imread(rgb_path)
# mask = exr_loader(mask_path, ndim=1)
# mask = np.array(mask * 255, np.int32)
# _meta = load_meta(meta_path)
#
# _mask_sem = np.full(mask.shape, 0)
# for i in range(len(_meta)):
#     _mask_sem[mask == _meta[i]["index"]] = _meta[i]["label"]
#
# print(np.unique(_mask_sem))
# _mask_sem = np.repeat(_mask_sem[:, :, np.newaxis], 3, axis=2)
# print(_mask_sem.shape)
#
# rgb[_mask_sem == 0] = 255
# print(np.unique(rgb))


depth_path = '/home/zl/DepthSensorSimulator/atest_all/00024/0007_depth_120.exr'
simdepth_path = '/home/zl/DepthSensorSimulator/atest_all/00024/0007_simDepthImage.exr'
mask_path = '/home/zl/DepthSensorSimulator/atest_all/00024/0007_mask.exr'

depth = cv2.imread(depth_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
print(depth.shape)
simdepth = cv2.imread(simdepth_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
print(np.unique(simdepth))
mask = cv2.imread(mask_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
print(mask.shape)

# cv2.imshow('rgb', mask)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
cv2.imwrite('/home/zl/0007_depth_120.png', depth*255)
cv2.imwrite('/home/zl/0007_simDepthImage.png', simdepth*255)
cv2.imwrite('/home/zl/0007_mask.png', mask*255)

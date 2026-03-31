import numpy as np
import cv2


def project_object_to_depth_image(object_points, camera_matrix, rotation_matrix, translation_vector, image_size):
    # 透视投影
    projected_points, _ = cv2.projectPoints(object_points, rotation_matrix, translation_vector, camera_matrix, np.zeros(5))

    # 将3D点从世界坐标系转换到相机坐标系
    projected_points_in_camera = np.dot(rotation_matrix, object_points.T).T + translation_vector.reshape((1, 3))

    # 生成深度图像
    depth_image = np.zeros(image_size, dtype=np.float32)

    for point, object_point in zip(projected_points.reshape(-1, 2), projected_points_in_camera):
        x, y = map(int, point)
        if y < image_size[0] and x < image_size[1]:
            depth_image[y, x] = object_point[2]  # 使用物体在相机坐标系下的 Z 值

    return depth_image


if __name__ == '__main__':
    from utils.utils import parse_model
    fx = 605.5621337890625
    fy = 605.5621337890625
    cx = 320.8178405761719
    cy = 238.266845703125
    scale = (640 / 640, 480 / 480)
    cam_intrinsic = np.array([[fx * scale[0], 0, cx * scale[0]],
                              [0, fy * scale[1], cy * scale[0]],
                              [0, 0, 1]])
    model_points = parse_model(cam_intrinsic=cam_intrinsic, resolution=(240, 320),
                               obj_dir='/home/zl/data/cad_model_linemod') * 1000

    R = np.array([-0.6535629782078387, 0.5426006295169389, 0.527674132740958, -0.08715602690312764, 0.6385860370211653,
                  -0.7645990454454307, -0.7518372566523701, -0.5457036101854419, -0.37006527713366144]).reshape(3, 3)
    R1 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    R = R1 @ R
    t = np.array([82.99999644633888, 30.00000131875954, 518.99999248659])

    depth_map = project_object_to_depth_image(object_points=model_points[3], camera_matrix=cam_intrinsic,
                                              rotation_matrix=R, translation_vector=t, image_size=(480, 640))
    depth_map = cv2.applyColorMap(cv2.convertScaleAbs(depth_map, alpha=255.0/np.max(depth_map)),
                                  cv2.COLORMAP_JET)
    # 显示深度图像
    cv2.imshow("Depth Image", depth_map)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # import matplotlib.pyplot as plt
    # from mpl_toolkits.mplot3d import Axes3D
    #
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    #
    # x = model_points[2][:, 0]
    # y = model_points[2][:, 1]
    # z = model_points[2][:, 2]
    # ax.scatter(x, y, z)
    #
    # ax.set_xlabel('X')
    # ax.set_ylabel('Y')
    # ax.set_zlabel('Z')
    #
    # plt.show()

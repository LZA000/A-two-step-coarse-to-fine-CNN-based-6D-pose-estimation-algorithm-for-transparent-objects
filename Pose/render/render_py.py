import numpy as np
from glumpy import app, gl, gloo, data, log
import logging

log.setLevel(logging.ERROR)  # ERROR, WARNING, DEBUG, INFO
from RT_transform import quat2mat


class Render_Py:
    vertex = """
    uniform mat4   u_model;         // Model matrix
    uniform mat4   u_view;          // View matrix
    uniform mat4   u_projection;    // Projection matrix
    attribute vec3 position;
    attribute vec2 texcoord;
    varying vec2   v_texcoord;

    void main()
    {
        // Assign varying variables
        v_texcoord = texcoord;

        // Final position
        gl_Position = u_projection * u_view * u_model * vec4(position, 1.0);
    }
    """

    fragment = """
    uniform sampler2D u_texture;  // Texture
    varying vec2      v_texcoord; // Interpolated fragment texture coordinates (in)

    void main()
    {
        // Get texture color
        vec4 t_color = texture2D(u_texture, v_texcoord);

        // Final color
        gl_FragColor = t_color;
    }
    """

    def __init__(self, model_folder, K, width=640, height=480, zNear=0.25, zFar=6.0):
        # width=640, height=480
        self.width = width
        self.height = height
        self.zNear = zNear
        self.zFar = zFar
        self.K = K
        self.model_folder = model_folder

        self.rgb_buffer = np.zeros((self.height, self.width, 4), dtype=np.float32)
        self.depth_buffer = np.zeros((self.height, self.width), dtype=np.float32)

        log.info("Loading mesh")
        # 将obj文件的顶点和面数据转换为numpy
        vertices, indices = data.objload("{}/untitled.obj".format(model_folder), rescale=False)
        self.render_kernel = gloo.Program(self.vertex, self.fragment)
        self.render_kernel.bind(vertices)
        log.info("Loading texture")
        # png
        self.render_kernel["u_texture"] = np.copy(data.load("{}/texture_map.jpg".format(model_folder))[::-1, :, :])

        self.render_kernel["u_model"] = np.eye(4, dtype=np.float32)
        u_projection = self.my_compute_calib_proj(K, width, height, zNear, zFar)
        self.render_kernel["u_projection"] = np.copy(u_projection)

        self.window = app.Window(width=width, height=height, visible=False)
        print("self.window: ", self.window)
        print("self.render_kernel at init: ", self.render_kernel)

        @self.window.event
        def on_draw(dt):
            self.window.clear()
            gl.glDisable(gl.GL_BLEND)
            gl.glEnable(gl.GL_DEPTH_TEST)
            self.render_kernel.draw(gl.GL_TRIANGLES)
            gl.glReadPixels(0, 0, self.width, self.height, gl.GL_RGBA, gl.GL_FLOAT, self.rgb_buffer)
            gl.glReadPixels(0, 0, self.width, self.height, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, self.depth_buffer)

        @self.window.event
        def on_init():
            gl.glEnable(gl.GL_DEPTH_TEST)

    def render(self, r, t, r_type="quat", K=None):
        # 参数r和t表示相机相对于模型的选择和位移
        if r_type == "quat":
            R = quat2mat(r)
        elif r_type == "mat":
            R = r
        self.render_kernel["u_view"] = self._get_view_mtx(R, t)
        if K is not None:
            u_projection = self.my_compute_calib_proj(K, self.width, self.height, self.zNear, self.zFar)
            self.render_kernel["u_projection"] = np.copy(u_projection)
        app.run(framecount=0, framerate=0)

        rgb_gl = np.flipud(self.rgb_buffer)
        depth_gl = np.flipud(self.depth_buffer)

        bgr_gl = rgb_gl[:, :, [2, 1, 0]]  # convert to BGR format as cv2
        bgr_gl *= 255

        depth_bg = depth_gl == 1
        depth_gl = 2 * self.zFar * self.zNear / (self.zFar + self.zNear - (self.zFar - self.zNear) * (2 * depth_gl - 1))
        depth_gl[depth_bg] = 0
        return bgr_gl, depth_gl

    def __del__(self):
        self.window.close()

    def my_compute_calib_proj(self, K, w, h, zNear, zFar):
        u0 = K[0, 2] + 0.5
        v0 = K[1, 2] + 0.5
        fu = K[0, 0]
        fv = K[1, 1]
        L = +(u0) * zNear / -fu
        T = +(v0) * zNear / fv
        R = -(w - u0) * zNear / -fu
        B = -(h - v0) * zNear / fv
        proj = np.zeros((4, 4))
        proj[0, 0] = 2 * zNear / (R - L)
        proj[1, 1] = 2 * zNear / (T - B)
        proj[2, 2] = -(zFar + zNear) / (zFar - zNear)
        proj[2, 0] = (R + L) / (R - L)
        proj[2, 1] = (T + B) / (T - B)
        proj[2, 3] = -1.0
        proj[3, 2] = -(2 * zFar * zNear) / (zFar - zNear)
        return proj

    def _get_view_mtx(self, R, t):
        u_view = np.eye(4, dtype=np.float32)
        u_view[:3, :3], u_view[:3, 3] = R, t.squeeze()
        yz_flip = np.eye(4, dtype=np.float32)
        yz_flip[1, 1], yz_flip[2, 2] = -1, -1
        u_view = yz_flip.dot(u_view)  # OpenCV to OpenGL camera system
        u_view = u_view.T  # OpenGL expects column-wise matrix format
        return u_view


if __name__ == "__main__":
    from utils.utils import matrix2quaternion, conjugate_quaternion
    # from utils.utils import quaternion_to_matrix, euler_to_matrix
    from pyquaternion import Quaternion

    model_folder = "/home/zl/data/cad_model_linemod (copy)/cylinder"

    dataset = 'linemod'

    if dataset == 'sim':
        fx = 446.31
        fy = 446.31
        cx = 640 * 0.5 - 0.5
        cy = 480 * 0.5 - 0.5
        scale = (1280 / 1280, 720 / 720)
        cam_intrinsic = np.array([[fx * scale[0], 0, cx],
                                  [0, fy * scale[1], cy],
                                  [0, 0, 1]])
    elif dataset == 'linemod':
        fx = 605.5621337890625
        fy = 605.5621337890625
        cx = 320.8178405761719
        cy = 238.266845703125
        scale = (640 / 640, 480 / 480)
        cam_intrinsic = np.array([[fx * scale[0], 0, cx * scale[0]],
                                  [0, fy * scale[1], cy * scale[0]],
                                  [0, 0, 1]])

    Render = Render_Py(model_folder=model_folder, K=cam_intrinsic)
    # # quat = np.array([-0.6844795346260071, -0.6744225025177002, -0.17613153159618378, 0.2135877013206482])
    # quat = Quaternion(-0.4727822542190552, -0.8588306307792664, -0.15152771770954132, 0.1261993944644928)
    # # quat = np.roll(quat, -1)
    # t = np.array([-0.1656874716281891, 0.14921005070209503, 0.6404107213020325])

    rmat = np.array([0.09066013643503462, 0.8744954690964238, -0.47648548161663556, 0.9950525179450047,
                     -0.06002083755246033, 0.07917061065096923, 0.040635282611646395, -0.481305696610142,
                     -0.8756104157773059]).reshape((3, 3))
    t = np.array([111.91591227248773, 7.753329064936754, 597.5701198926267]) * 0.001

    quat = matrix2quaternion(rmat)
    quat = conjugate_quaternion(quat)

    #
    # rmatrix = quaternion_to_matrix(quat)
    # rmatrix = np.linalg.inv(rmatrix)
    # print(rmatrix)
    # quat = matrix2quaternion(rmatrix)
    # print(quat)
    # quat = quat.conjugate
    # print(quat)

    render_rgb, render_depth = Render.render(r=quat, t=t)
    # print(np.all(render_rgb == np.mod(render_rgb, 1)))
    print(np.max(render_depth))
    print(np.unique(render_depth))

    render_depth = render_depth * 255
    render_depth = render_depth.astype(np.uint8)

    render_rgb = render_rgb.astype(np.uint8)

    from PIL import Image

    img = Image.fromarray(render_rgb)
    img.save('render6_r1.jpg')

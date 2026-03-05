import sys
import numpy as np
import pygame
from OpenGL.GL import *
from OpenGL.GLU import *
import json
import pickle
from typing import Tuple, Optional
import time
from dataclasses import dataclass
from pathlib import Path
from Utils.gs_utils import *

@dataclass
class CameraPose:
    """相机位姿数据结构"""
    position: np.ndarray  # [x, y, z]
    rotation: np.ndarray  # 四元数 [w, x, y, z]
    fov: float = 60.0
    aspect: float = 1.0
    near: float = 0.1
    far: float = 100.0

class GaussianScene:
    """高斯场景管理器"""
    def __init__(self, gaussian_file: str):
        self.points = None
        self.num_points = None
        self.plydata = self.load_gaussians(gaussian_file)
        
    def load_gaussians(self, filepath: str):
        """加载高斯文件（支持.ply/.splat格式）"""
        if filepath.endswith('.ply'):
            return self.load_ply(filepath)
        elif filepath.endswith('.splat'):
            return self.load_splat(filepath)
        else:
            raise ValueError(f"不支持的文件格式: {filepath}")
    
    def load_ply(self, filepath: str):
        """加载PLY格式并修改其内部坐标值实现中心化"""
        from plyfile import PlyData
        plydata = PlyData.read(filepath)
        
        # 1. 提取原始坐标
        raw_x = np.asarray(plydata.elements[0]["x"])
        raw_y = np.asarray(plydata.elements[0]["y"])
        raw_z = np.asarray(plydata.elements[0]["z"])
        raw_points = np.stack((raw_x, raw_y, raw_z), axis=1)
        
        # 2. 计算质心
        self.centroid = raw_points.mean(axis=0)
        
        # 3. 直接修改 plydata 对象内部的数据
        # 注意：必须确保赋值的数据类型与原始 ply 字段一致（通常是 float32）
        plydata.elements[0]["x"] = (raw_x - self.centroid[0]).astype(np.float32)
        plydata.elements[0]["y"] = (raw_y - self.centroid[1]).astype(np.float32)
        plydata.elements[0]["z"] = (raw_z - self.centroid[2]).astype(np.float32)
        
        # 4. 同步更新类实例的 points 缓存用于计算 fit_view
        self.points = np.stack((
            plydata.elements[0]["x"],
            plydata.elements[0]["y"],
            plydata.elements[0]["z"]
        ), axis=1)
        
        self.num_points = len(self.points)
        print(f"加载并中心化PLY: {filepath}")
        print(f"原始偏移量 (Centroid): {self.centroid}")
        
        return plydata  # [x, y, z, scale, rot, opacity, sh]
    
    def load_splat(self, filepath: str):
        """加载.splat格式（压缩格式）"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        return data['gaussians']

class GSViewer:
    """3DGS实时渲染查看器"""
    
    def __init__(self, width=1280, height=720, title="3DGS Viewer"):
        pygame.init()
        pygame.key.stop_text_input()
        pygame.display.set_mode((width, height), pygame.OPENGL | pygame.DOUBLEBUF)
        pygame.display.set_caption(title)
        
        self.width = width
        self.height = height
        self.clock = pygame.time.Clock()
        self.running = True
        self.last_time = time.time()
        
        # 相机参数
        self.camera = CameraPose(
            position=np.array([0.0, 0.0, 3.0]),
            rotation=np.array([1.0, 0.0, 0.0, 0.0])  # 单位四元数
        )
        
        # 交互参数
        self.mouse_sensitivity = 0.002
        self.move_speed = 0.01
        self.rotate_speed = 0.001
        self.zoom_speed = 0.1
        
        # 鼠标状态
        self.mouse_pressed = False
        self.last_mouse_pos = (0, 0)
        
        # 初始化OpenGL
        self.init_gl()

        pygame.font.init()
        self.font = pygame.font.SysFont('Consolas', 18) # 使用等宽字体方便对齐
        
        # 场景
        self.scene = None
        self.show_grid = True
        self.show_axes = True
        self.gs_path = None
        self.pre_computed_gs = None # 用于缓存加载好的GS数据
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def init_gl(self):
        """初始化OpenGL"""
        glClearColor(0.1, 0.1, 0.1, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        
        # 设置投影矩阵
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(self.camera.fov, self.width/self.height, 
                      self.camera.near, self.camera.far)
        
        glMatrixMode(GL_MODELVIEW)
        
    def load_scene(self, gaussian_file: str, max_sh_degree=3):
        """加载高斯场景并预缓存数据"""
        self.scene = GaussianScene(gaussian_file)
        self.gs_path = gaussian_file
        self.pre_computed_gs = get_precomputed_gs(self.scene.plydata, max_sh_degree=max_sh_degree)
        self.fit_view()
        
    def fit_view(self):
        """自动调整视图以包含所有点"""
        if self.scene is None or self.scene.num_points == 0:
            return
            
        # 计算场景边界框
        points = self.scene.points[:, :3]  # 假设前3列是xyz
        center = points.mean(axis=0)
        max_dist = np.max(np.linalg.norm(points - center, axis=1))
        
        # 调整相机位置
        self.camera.position = center + np.array([0, 0, -max_dist * 2]) # 相机位置：在点云中心的正后方（z 轴正方向），距离为max_dist * 2；
        self.camera.rotation = np.array([1.0, 0.0, 0.0, 0.0]) # 四元数[1,0,0,0]表示 “无旋转”
        
    def handle_events(self):
        """处理输入事件"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                
            elif event.type == pygame.KEYDOWN:
                self.handle_keydown(event)
                
            elif event.type == pygame.KEYUP:
                self.handle_keyup(event)
                
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button in [1, 3]:  # 左键或右键
                    self.mouse_pressed = True
                    self.last_mouse_pos = pygame.mouse.get_pos()
                    
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button in [1, 3]:
                    self.mouse_pressed = False
                    
            elif event.type == pygame.MOUSEMOTION:
                self.handle_mouse_motion(event)
                
            elif event.type == pygame.MOUSEWHEEL:
                self.handle_mouse_wheel(event)
    
    def handle_keydown(self, event):
        """处理键盘按下"""
        # 退出
        if event.key == pygame.K_ESCAPE:
            self.running = False
            
        # 显示选项
        elif event.key == pygame.K_g:
            self.show_grid = not self.show_grid
        elif event.key == pygame.K_a:
            self.show_axes = not self.show_axes
            
        # 重置视图
        elif event.key == pygame.K_r:
            self.fit_view()
            
        # 保存当前视角
        elif event.key == pygame.K_n:
            self.save_camera_pose()
            
        # 加载视角
        elif event.key == pygame.K_l:
            self.load_camera_pose()
    
    def handle_keyup(self, event):
        pass
    
    def handle_mouse_motion(self, event):
        """处理鼠标移动"""
        if not self.mouse_pressed:
            return
            
        x, y = event.pos
        dx = x - self.last_mouse_pos[0]
        dy = y - self.last_mouse_pos[1]
        
        buttons = pygame.mouse.get_pressed()
        
        if buttons[0]:  # 左键拖拽：旋转
            self.rotate_camera(dx, dy)
        elif buttons[2]:  # 右键拖拽：平移
            self.pan_camera(dx, dy)
            
        self.last_mouse_pos = (x, y)
    
    def handle_mouse_wheel(self, event):
        """处理鼠标滚轮：缩放"""
        self.zoom_camera(event.y)
    
    def rotate_camera(self, dx, dy):
        """旋转相机（类似SIBR的鼠标控制）"""
        # 计算旋转角度
        yaw = -dx * self.rotate_speed
        pitch = -dy * self.rotate_speed
        
        # 获取当前旋转（四元数）
        q = self.camera.rotation
        
        # 创建绕Y轴旋转的四元数
        cos_yaw = np.cos(yaw * 0.5)
        sin_yaw = np.sin(yaw * 0.5)
        q_yaw = np.array([cos_yaw, 0, sin_yaw, 0])
        
        # 获取相机的右向量
        right = self.get_right_vector()
        
        # 创建绕右向量旋转的四元数
        cos_pitch = np.cos(pitch * 0.5)
        sin_pitch = np.sin(pitch * 0.5)
        q_pitch = np.array([cos_pitch, sin_pitch * right[0], 
                           sin_pitch * right[1], sin_pitch * right[2]])
        
        # 组合旋转
        q = self.quaternion_multiply(q_yaw, q)
        q = self.quaternion_multiply(q, q_pitch)
        q = q / np.linalg.norm(q)  # 归一化
        
        self.camera.rotation = q
    
    def pan_camera(self, dx, dy):
        """平移相机"""
        # 获取相机坐标系的方向向量
        right = self.get_right_vector()
        up = self.get_up_vector()
        
        # 计算平移量
        move_right = -dx * self.move_speed * 0.1
        move_up = dy * self.move_speed * 0.1
        
        # 更新相机位置
        self.camera.position += right * move_right
        self.camera.position -= up * move_up
    
    def zoom_camera(self, delta):
        """缩放相机"""
        forward = self.get_forward_vector()
        self.camera.position -= forward * delta * self.zoom_speed
    
    def get_forward_vector(self):
        """获取相机前向向量"""
        q = self.camera.rotation
        # 旋转(0,0,-1)向量
        v = np.array([0, 0, -1]) # OpenGL 默认的“前”是 -Z
        return self.rotate_vector(v, q)
    
    def get_right_vector(self):
        """获取相机右向量"""
        q = self.camera.rotation
        v = np.array([1, 0, 0])
        return self.rotate_vector(v, q)
    
    def get_up_vector(self):
        """获取相机上向量"""
        q = self.camera.rotation
        v = np.array([0, 1, 0])
        return self.rotate_vector(v, q)
    
    def rotate_vector(self, v, q):
        """用四元数旋转向量"""
        qv = np.array([0, v[0], v[1], v[2]])
        q_conj = np.array([q[0], -q[1], -q[2], -q[3]])
        qv_rot = self.quaternion_multiply(q, self.quaternion_multiply(qv, q_conj))
        return qv_rot[1:]
    
    def quaternion_multiply(self, q1, q2):
        """四元数乘法"""
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        
        return np.array([w, x, y, z])
    
    def update_camera_movement(self):
        """处理WASD键盘移动"""
        keys = pygame.key.get_pressed()
        forward = self.get_forward_vector()
        right = self.get_right_vector()
        
        if keys[pygame.K_w]:  # 前移
            self.camera.position -= forward * self.move_speed
        if keys[pygame.K_s]:  # 后移
            self.camera.position += forward * self.move_speed
        if keys[pygame.K_a]:  # 左移
            self.camera.position -= right * self.move_speed
        if keys[pygame.K_d]:  # 右移
            self.camera.position += right * self.move_speed
        if keys[pygame.K_q]:  # 上移
            self.camera.position += np.array([0, 1, 0]) * self.move_speed
        if keys[pygame.K_e]:  # 下移
            self.camera.position -= np.array([0, 1, 0]) * self.move_speed
        
        # --- 新增的 JK 旋转逻辑 ---
        # 旋转增量（弧度）
        rot_step = self.rotate_speed * 8

        if keys[pygame.K_j]:  # 视角左转 (绕世界 Y 轴正向旋转)
            self.apply_yaw_rotation(rot_step)
        if keys[pygame.K_k]:  # 视角右转 (绕世界 Y 轴负向旋转)
            self.apply_yaw_rotation(-rot_step)
    
    def apply_yaw_rotation(self, angle):
        """辅助函数：应用偏航角（Yaw）旋转"""
        # 创建绕世界 Y 轴 (0, 1, 0) 的旋转四元数
        cos_a = np.cos(angle * 0.5)
        sin_a = np.sin(angle * 0.5)
        q_yaw = np.array([cos_a, 0, sin_a, 0])
        
        # 组合当前旋转
        new_q = self.quaternion_multiply(q_yaw, self.camera.rotation)
        # 归一化防止数值漂移
        self.camera.rotation = new_q / np.linalg.norm(new_q)

    def draw_text_overlay(self):
        """在屏幕左上角显示相机参数"""
        # 1. 准备文本
        pos = self.camera.position
        rot = self.camera.rotation # [w, x, y, z]
        
        # 将四元数转为欧拉角（角度制）更直观，这里简单显示四元数
        info_lines = [
            f"Pos: X:{pos[0]:.2f} Y:{pos[1]:.2f} Z:{pos[2]:.2f}",
            f"Rot: W:{rot[0]:.2f} X:{rot[1]:.2f} Y:{rot[2]:.2f} Z:{rot[3]:.2f}",
            f"FOV: {self.camera.fov:.1f}",
            f"Speed: {self.move_speed:.3f}"
        ]

        # 2. 逐行渲染
        for i, text in enumerate(info_lines):
            # 渲染 Pygame Surface (白色文字，黑色背景)
            text_surface = self.font.render(text, True, (255, 255, 255), (0, 0, 0))
            text_data = pygame.image.tostring(text_surface, "RGBA", True)
            
            # 3. 使用 glWindowPos 设置文字在屏幕上的位置 (左上角开始)
            # OpenGL 坐标原点在左下角，所以 y 需要用 height 减去偏移
            glWindowPos2i(10, self.height - 25 - (i * 20))
            
            # 4. 绘制像素数据
            glDrawPixels(text_surface.get_width(), text_surface.get_height(), 
                        GL_RGBA, GL_UNSIGNED_BYTE, text_data)
        
    def render_frame(self):
        """渲染一帧：先画点云，再画辅助线"""
        # 1. 基础清理
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        # 2. 先渲染高斯点云 (作为背景)
        # 此时它会调用 glDrawPixels 填满整个屏幕
        if self.scene is not None:
            self.draw_gaussians()
            
        # --- 关键步骤：重置深度缓冲区 ---
        # 这样后续画的辅助线就不会因为点云的深度信息而被剔除
        # 并且它们会叠加在点云图像之上
        glClear(GL_DEPTH_BUFFER_BIT)

        # 3. 设置 3D 投影矩阵和相机视图
        glLoadIdentity()
        forward = self.get_forward_vector() # 设置相机视图矩阵
        up = self.get_up_vector()
        target = self.camera.position + forward

        # 确保 gluLookAt 与渲染器中的视角完全一致
        gluLookAt(self.camera.position[0], self.camera.position[1], self.camera.position[2],
                  target[0], target[1], target[2],
                  up[0], up[1], up[2])
        

        # 4. 渲染 3D 辅助工具 (它们现在会浮在点云上面)
        # 渲染坐标轴
        if self.show_axes:
            self.draw_axes()
        
        # 渲染网格
        if self.show_grid:
            self.draw_grid()
            
        # 5. 绘制文字信息 (HUD)
        # 文字不需要深度测试，直接覆盖
        glDisable(GL_DEPTH_TEST) 
        self.draw_text_overlay()
        glEnable(GL_DEPTH_TEST)

        pygame.display.flip()
            
    
    def draw_axes(self):
        """绘制坐标轴"""
        glLineWidth(2.0)
        
        # X轴 (红色)
        glColor3f(1.0, 0.0, 0.0)
        glBegin(GL_LINES)
        glVertex3f(0, 0, 0)
        glVertex3f(1, 0, 0)
        glEnd()
        
        # Y轴 (绿色)
        glColor3f(0.0, 1.0, 0.0)
        glBegin(GL_LINES)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 1, 0)
        glEnd()
        
        # Z轴 (蓝色)
        glColor3f(0.0, 0.0, 1.0)
        glBegin(GL_LINES)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 0, 1)
        glEnd()
    
    def draw_grid(self, size=10, step=1):
        """绘制网格"""
        glColor3f(0.5, 0.5, 0.5)
        glBegin(GL_LINES)
        
        for i in range(-size, size+1, step):
            # X方向线
            glVertex3f(i, 0, -size)
            glVertex3f(i, 0, size)
            # Z方向线
            glVertex3f(-size, 0, i)
            glVertex3f(size, 0, i)
        
        glEnd()
    
    def draw_gaussians(self):
        """使用 Rasterizer 渲染并显示结果"""
        if self.pre_computed_gs is None:
            return

        # 1. 获取当前相机参数
        view_params = self.get_current_camera_params()
        
        # 2. 调用 Rasterizer
        # 注意：如果你的渲染器支持，可以每一帧更新颜色(SH)
        # image = get_view_render_pic(view_params, self.pre_computed_gs)
        
        # 如果 get_view_render_pic 返回的是 [H, W, 3] 的 Torch Tensor 或 Numpy
        with torch.no_grad():
            image_tensor = get_view_render_pic(view_params, self.pre_computed_gs)
            
        # 3. 将图像转换为 Pygame 可用的 Surface
        # 假设返回的是 [C, H, W] 且在 GPU 上
        if isinstance(image_tensor, torch.Tensor):
            img_np = (image_tensor.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        else:
            # img_np = (image_tensor * 255).astype(np.uint8)
            # 简单的 Gamma 校准代码示例
            # img_np = np.power(image_tensor, 1.0/2.2) # 应用 Gamma 校正
            img_np = (np.clip(image_tensor, 0, 1) * 255).astype(np.uint8)

        # 创建 Pygame Surface 并绘制
        # 由于 OpenGL 开启，我们需要用 glDrawPixels 或者把图像贴到全屏 Quad 上
        # 这里使用最快的方法：直接用 glDrawPixels
        glWindowPos2i(0, 0)
        glDrawPixels(self.width, self.height, GL_RGB, GL_UNSIGNED_BYTE, img_np[::-1]) # 翻转 Y 轴
    
    def get_current_camera_params(self):
        """将当前 Pygame 相机状态转换为 Rasterizer 所需参数"""
        # 1. 计算 View Matrix (R, T)
        # 获取相机在世界坐标系下的基向量
        forward = self.get_forward_vector()
        right = self.get_right_vector()
        up = self.get_up_vector()
        
        # 构造旋转矩阵 R (World to Camera)
        # R 是从世界到相机的旋转，即相机基向量矩阵的逆（转置）
        R = np.array([right, up, -forward]) # 注意 OpenGL 前向是 -Z
        
        # 计算平移 T = -R * camera_position
        T = -R @ self.camera.position

        # 2. 构造符合 get_camera_view 格式的对象
        # 模拟 scene 结构
        fx = (self.width / 2) / np.tan(np.radians(self.camera.fov) / 2)
        fy = (self.height / 2) / np.tan(np.radians(self.camera.fov) / 2)
        
        # 构造 Poses: [R|T] 4x4
        pose = torch.eye(4)
        pose[:3, :3] = torch.from_numpy(R).float()
        pose[:3, 3] = torch.from_numpy(T).float()

        scene_mock = {
            'images': [torch.zeros((3, self.height, self.width))],
            'viewpoint_cameras': {
                'intrinsics': torch.tensor([[[fx, 0, self.width/2], [0, fy, self.height/2], [0, 0, 1]]]),
                'poses': [pose]
            }
        }
        return get_camera_view(scene_mock)
    
    def save_camera_pose(self, filename="camera_pose.json"):
        """保存相机位姿"""
        pose_dict = {
            'position': self.camera.position.tolist(),
            'rotation': self.camera.rotation.tolist(),
            'fov': self.camera.fov
        }
        with open(filename, 'w') as f:
            json.dump(pose_dict, f, indent=2)
        print(f"相机位姿已保存到 {filename}")
    
    def load_camera_pose(self, filename="camera_pose.json"):
        """加载相机位姿"""
        try:
            with open(filename, 'r') as f:
                pose_dict = json.load(f)
            self.camera.position = np.array(pose_dict['position'])
            self.camera.rotation = np.array(pose_dict['rotation'])
            self.camera.fov = pose_dict.get('fov', 60.0)
            print(f"已加载相机位姿: {filename}")
        except FileNotFoundError:
            print(f"文件不存在: {filename}")
    
    def get_rasterizer_input(self):
        """获取rasterizer接口需要的相机参数"""
        # 这里需要根据你的rasterizer接口格式调整
        return {
            'position': self.camera.position,
            'rotation': self.camera.rotation,
            'fov': self.camera.fov,
            'width': self.width,
            'height': self.height
        }
    
    def run(self):
        """主循环"""
        print("3DGS Viewer启动")
        print("控制说明:")
        print("  WASD/QE: 移动相机")
        print("  鼠标左键拖拽: 旋转视角")
        print("  鼠标右键拖拽: 平移")
        print("  鼠标滚轮: 缩放")
        print("  G: 显示/隐藏网格")
        print("  A: 显示/隐藏坐标轴")
        print("  R: 重置视图")
        print("  S: 保存相机位姿")
        print("  L: 加载相机位姿")
        print("  ESC: 退出")
        
        while self.running:
            # 计算帧时间
            current_time = time.time()
            delta_time = current_time - self.last_time
            self.last_time = current_time
            
            # 处理输入
            self.handle_events()
            self.update_camera_movement()
            
            # 渲染
            self.render_frame()
            
            # 控制帧率
            self.clock.tick(60)
            
            # 显示FPS
            fps = self.clock.get_fps()
            pygame.display.set_caption(f"3DGS Viewer - FPS: {fps:.1f}")
        
        pygame.quit()

def main():
    """主函数"""
    viewer = GSViewer(width=1024, height=768)
    
    # 加载高斯文件（替换为你的文件路径）
    gaussian_file = "tmp0epkl5ud.ply"  # 或 .ply
    gaussian_file = "point_cloud_seg_3dgs.ply"  # 或 .ply
    if Path(gaussian_file).exists():
        # viewer.load_scene(gaussian_file, max_sh_degree=3)
        viewer.load_scene(gaussian_file, max_sh_degree=3)
    else:
        print(f"警告: 高斯文件不存在: {gaussian_file}")
        print("将使用虚拟场景进行演示")
    
    viewer.run()

if __name__ == "__main__":
    main()
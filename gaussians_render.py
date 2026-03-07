import os

import math
import os
import torch
from argparse import ArgumentParser
from gaussian_renderer import render_post
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams
from gaussian_hierarchy._C import expand_to_size, get_interpolation_weights
from utils.graphics_utils import getProjectionMatrix
import time

@torch.no_grad()
class OptimizedCamera:
    def __init__(self, location_z=0.5, base_resolution=(1600, 1600), base_fov=(1.5702239321987697, 1.5697520860443832)):
        # 固定参数
        self.primx = 0.5
        self.primy = 0.5
        self.zfar = 100.0
        self.znear = 0.01
        self.location_z = location_z
        self.data_device = torch.device("cuda")
        
        # 预计算固定投影矩阵
        self.image_width, self.image_height = base_resolution
        self.FoVx, self.FoVy = base_fov
        self.proj_matrix = self._precompute_projection_matrix().to(self.data_device)
        
        # 初始化可更新参数
        self.R = torch.eye(3, device=self.data_device)
        self.T = torch.zeros(3, device=self.data_device)
        self.trans = torch.zeros(3, device=self.data_device)
        self.scale = 1.0
        
        # 预分配显存缓冲区
        self.world_view_buffer = torch.zeros((4, 4), device=self.data_device)
        self.full_proj_buffer = torch.zeros((4, 4), device=self.data_device)
        self.camera_center_buffer = torch.zeros(3, device=self.data_device)
        self.translate=torch.zeros(3, device=self.data_device)
        
        # 首次更新
        self.update_view_matrix()

    def _precompute_projection_matrix(self):
        return getProjectionMatrix(
            znear=self.znear, zfar=self.zfar,
            fovX=self.FoVx, fovY=self.FoVy,
            primx=self.primx, primy=self.primy
        ).transpose(0, 1)

    def update_pose(self, angle_rad, location):
        """动态更新相机位姿"""
        # 构造c2w矩阵（优化GPU计算）
        sin_θ = math.sin(angle_rad)
        cos_θ = math.cos(angle_rad)
        
        c2w = torch.tensor([
            [sin_θ, 0.0, cos_θ, location[0]],
            [-cos_θ, 0.0, sin_θ, location[1]],
            [0.0, -1.0, 0.0, self.location_z],
            [0.0, 0.0, 0.0, 1.0]
        ], device=self.data_device)
        
        # 坐标系转换
        c2w[:3, 1:3] *= -1
        
        # 计算w2c并分解R/T
        w2c = torch.linalg.inv(c2w)
        self.R = w2c[:3, :3].T.contiguous()
        self.T = w2c[:3, 3]

        self.update_view_matrix()

    def update_view_matrix(self):
        """优化矩阵更新计算"""
        # 构造world_view_transform
        self.world_view_buffer[:3, :3] = self.R
        self.world_view_buffer[3, :3] = self.T
        self.world_view_buffer[3, 3] = 1.0
        
        # 计算full_proj_transform
        self.full_proj_buffer[:] = self.world_view_buffer @ self.proj_matrix
        
        # 计算相机中心
        inv_view = torch.linalg.inv(self.world_view_buffer)
        self.camera_center_buffer[:] = inv_view[3, :3]

    @property
    def world_view_transform(self):
        return self.world_view_buffer

    @property
    def full_proj_transform(self):
        return self.full_proj_buffer

    @property
    def camera_center(self):
        return self.camera_center_buffer
    
@torch.no_grad()
class Render:
    def __init__(self, tau, location_z, resolution, source_path):
        parser = ArgumentParser(description="Rendering script parameters")
        lp = ModelParams(parser)
        pp = PipelineParams(parser)
        parser.set_defaults(
            source_path=source_path,
            model_path=os.path.join(source_path, "output"),
            hierarchy=os.path.join(source_path, "output/merged.hier"),
            out_dir=os.path.join(source_path, "output/renders"),
            scaffold_file=os.path.join(source_path, "output/scaffold/point_cloud/iteration_30000")
        )

        args = parser.parse_args([])
        dataset = lp.extract(args)
        pipe = pp.extract(args)

        gaussians = GaussianModel(dataset.sh_degree)
        gaussians.active_sh_degree = dataset.sh_degree
        scene = Scene(dataset, gaussians, resolution_scales=[1], create_from_hier=True)
        self.pipe = pipe
        self.camera = OptimizedCamera(base_resolution=resolution, location_z=location_z)
        self.tanfovx = math.tan(self.camera.FoVx * 0.5)
        self.threshold = (2 * (tau + 0.5)) * self.tanfovx * (2.0 / self.camera.image_width)
        self.render_indices = torch.zeros(scene.gaussians._xyz.size(0)).int().cuda()
        self.parent_indices = torch.zeros(scene.gaussians._xyz.size(0)).int().cuda()
        self.nodes_for_render_indices = torch.zeros(scene.gaussians._xyz.size(0)).int().cuda()
        self.interpolation_weights = torch.zeros(scene.gaussians._xyz.size(0)).float().cuda()
        self.num_siblings = torch.zeros(scene.gaussians._xyz.size(0)).int().cuda()
        self.gaussians = scene.gaussians
    
    @torch.no_grad()
    def render(self, location, angle):
        t = time.time()
        self.camera.update_pose(angle, location)

        to_render = expand_to_size(
            self.gaussians.nodes,
            self.gaussians.boxes,
            self.threshold,
            self.camera.camera_center,
            torch.zeros((3)),
            self.render_indices,
            self.parent_indices,
            self.nodes_for_render_indices)
        
        indices = self.render_indices[:to_render].int().contiguous()
        node_indices = self.nodes_for_render_indices[:to_render].contiguous()

        get_interpolation_weights(
            node_indices,
            self.threshold,
            self.gaussians.nodes,
            self.gaussians.boxes,
            self.camera.camera_center.cpu(),
            torch.zeros((3)),
            self.interpolation_weights,
            self.num_siblings
        )

        image = torch.clamp(render_post(
            self.camera, 
            self.gaussians, 
            self.pipe, 
            torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda"), 
            render_indices=indices,
            parent_indices = self.parent_indices,
            interpolation_weights = self.interpolation_weights,
            num_node_kids = self.num_siblings, 
            use_trained_exp=False
            )["render"], 0.0, 1.0)
        print(time.time() - t)
        torch.cuda.empty_cache()
        image_np = image.mul(255).byte().cpu().numpy().transpose(1, 2, 0)  # (H, W, C)
        return image_np

import os

import numpy as np
import torch
import trimesh
import yaml

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Tuple, Optional

import teethland.data.transforms as T
from teethland import PointTensor

from . import DIR_CURR, DIR_PROJECT
from .fullnet import FullNet
from .regist import mesh_registration
from .utils import collate_downsample



class Inference:
    class Args(BaseModel):
        path_config: str = os.path.join(DIR_CURR, "config.yaml")
        path_ckpt_instseg: str = os.path.join(DIR_PROJECT, "checkpoints/instseg_full.ckpt")
        
        # model
        in_channel: int = 6
        num_classes: int = 7
        
        # transform
        uniform_density_voxel_size: Tuple[float, float] = [0.025, 0.01]
        MEAN: Optional[List[float]] = None  # [2.0356, -0.6506, -90.0502]
        STD: float = 17.3281  # mm
        clean: bool = True
        
        # template
        with_regist: bool = True
        template_lower: str = os.path.join(DIR_CURR, "templates/5OL9XCLF_lower.obj")
        template_upper: str = os.path.join(DIR_CURR, "templates/0LF355FQ_upper.obj")
        
        device: str = "cuda"
    
    
    class Results(BaseModel):
        instances: torch.Tensor
        labels: torch.Tensor
        matrix: Optional[torch.Tensor] = None
        
        model_config = {
            "arbitrary_types_allowed": True
        }
    
    
    def __init__(self, args: Args):
        self.args = args
        self.config = self.load_config(args)
        self.model = self.build_model().to(args.device)
        self.transform = self.build_pre_transform()
        self.use_boundary_aware = self.config["datamodule"]["boundary_aware"]["use"]
        
        if self.args.with_regist:
            self.template_upper = trimesh.load_mesh(args.template_upper)
            self.template_lower = trimesh.load_mesh(args.template_lower)

    
    
    @classmethod
    def load_config(clss, args: Args):
        with open(args.path_config) as f:
            config = yaml.load(f.read(), Loader=yaml.FullLoader)
        config["model"]["instseg"]["checkpoint_path"] = args.path_ckpt_instseg
        return config
        
    
    def build_model(self):
        args = self.args
        config = self.config
        model = FullNet(
            in_channels=args.in_channel,
            num_classes=args.num_classes,
            **config['model'],
            out_dir=None,
        )
        return model
    
    
    def build_pre_transform(self):
        args = self.args
        default_transforms = T.Compose(
            T.UniformDensityDownsample(args.uniform_density_voxel_size[0]),
            T.UniformDensityDownsample(args.uniform_density_voxel_size[0]),
            T.XYZAsFeatures(),
            T.NormalAsFeatures(),
            T.ToTensor(),
        )
        pre_transform = T.Compose(
            T.ZScoreNormalize(args.MEAN, args.STD),
            T.PoseNormalize() if args.clean else dict,
            T.InstanceCentroids(),
            default_transforms,
        )
        return pre_transform
    
    
    def build_batch_point_tensor(self, mesh: trimesh.Trimesh, is_lower: bool):
        info = dict(
            points=mesh.vertices,
            triangles=mesh.faces,
            normals=mesh.vertex_normals,
            point_count=mesh.vertices.shape[0],
            triangle_count=mesh.faces.shape[0],
        )
        
        sample = self.transform(**info)
        batch = [sample]
        batch_dict = {key: [d[key] for d in batch] for key in batch[0]}

        # collate input points and features
        point_counts = torch.stack(batch_dict['point_count'])
        x = PointTensor(
            coordinates=torch.cat(batch_dict['points']),
            features=torch.cat(batch_dict['features']),
            batch_counts=point_counts,
        )

        x.cache['instseg_downsample_idxs'] = collate_downsample(
            batch_dict['point_count'],
            batch_dict['ud_downsample_idxs_1'],
            batch_dict['ud_downsample_count_1'],
        )
        x.cache['landmarks_downsample_idxs'] = collate_downsample(
            batch_dict['point_count'],
            batch_dict['ud_downsample_idxs_2'],
            batch_dict['ud_downsample_count_2'],
        )
        x.cache["is_lower"] = torch.as_tensor([is_lower])
        return x
    
    
    def regist_mesh(self, mesh: trimesh.Trimesh, is_lower: bool):
        mesh_template = self.template_lower if is_lower else self.template_upper
        mesh_registed, matrix = mesh_registration(mesh.copy(), mesh_template.copy())
        return mesh_registed, matrix
    
    
    @torch.no_grad
    def infer(self, mesh: trimesh.Trimesh, is_lower: bool) -> Results:
        if self.args.with_regist:
            mesh, matrix = self.regist_mesh(mesh, is_lower=is_lower)
        else:
            matrix = None
        
        x = self.build_batch_point_tensor(mesh, is_lower)
        
        instances, labels = self.model(x.to(self.args.device))
        labels = instances.new_tensor(
            features=torch.where(instances.F >= 0, labels.F[instances.F], 0),
        )
        return self.Results(
            instances=instances.F.cpu(),
            labels=labels.F.cpu(),
            matrix=torch.as_tensor(matrix).cpu(),
        )

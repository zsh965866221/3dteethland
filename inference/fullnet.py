from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import cv2
import pytorch_lightning as pl
import torch
from torch_scatter import scatter_mean

import teethland
from teethland import PointTensor
import teethland.data.transforms as T
from teethland.cluster import learned_region_cluster
import teethland.nn as nn


def teeth_classes_to_labels(classes: PointTensor, is_lower, distinguish_upper_lower: bool=False) -> PointTensor:

    # determine tooth instances on the right side of the arch
    right_mask = torch.zeros(0, dtype=torch.bool, device=classes.C.device)
    for batch_idx in range(classes.batch_size):
        is_incisor = (classes.batch_indices == batch_idx) & (classes.F <= 1)
        is_incisor = torch.nonzero(is_incisor)[:, 0]
        is_incisor = is_incisor[torch.argsort(classes.C[is_incisor, 1])[:4]]

        if is_incisor.shape[0] <= 2:
            zero_x = 0.0
        else:
            weights = 1 - classes.F[is_incisor] / 2
            zero_x = torch.sum(weights * classes.C[is_incisor, 0]) / torch.sum(weights)

        right = classes.batch(batch_idx).C[:, 0] < zero_x
        right_mask = torch.cat((right_mask, right))

    # make room for third molars
    labels = classes.clone()
    labels.F[labels.F >= 7] += 1

    # fix duplicate classes on one side, introducing third molars
    labels = reorder_teeth(labels, right_mask)
    labels = reorder_teeth(labels, ~right_mask)

    # translate index label to FDI label
    if distinguish_upper_lower:
        labels.F += 12 * (labels.F >= 8)
    else:
        labels.F = torch.clip(labels.F, 0, 7)
        labels.F += 20 * torch.as_tensor(is_lower, device=labels.F.device, dtype=labels.F.dtype)
        
    labels.F += 11 + 10 * right_mask
    
    return labels

def determine_rot_matrix(
    centroids: PointTensor,
    verbose: bool=False,
):
    X, Y, _ = centroids.C.T.cpu().numpy()
    _, _, degrees = cv2.fitEllipse(np.column_stack((X, Y)))
    if degrees > 90:
        degrees = degrees - 180
    angle = -degrees / 180 * np.pi
    cosval, sinval = np.cos(angle), np.sin(angle)

    R = np.array([
        [cosval, -sinval, 0, 0],
        [sinval, cosval,  0, 0],
        [0,       0,      1, 0],
        [0,       0,      0, 1],
    ])
    R = torch.from_numpy(R).to(centroids.C)        

    if verbose:
        import matplotlib.pyplot as plt
        new_coords = centroids.C @ R.T
        new_coords = new_coords.cpu().numpy()
        plt.scatter(X, Y, label='Original')
        plt.scatter(new_coords[:, 0], new_coords[:, 1], label='Rotated')
        # plt.contour(X_coord, Y_coord, Z_coord, levels=[1], colors=('r'), linewidths=2)
        # plt.scatter(xs, ys)
        plt.legend()
        plt.show(block=True)


    return R

def reorder_teeth(
    classes: PointTensor,
    side_mask,
    dist_thresh_nonmolar: float=0.35,
    dist_thresh_molar: float=0.5,
) -> PointTensor:
    # fix teeth labels iteratively on one side
    side_idxs = torch.nonzero(side_mask)[:, 0]
    side_classes = classes[side_idxs]
    sort_cols = torch.column_stack((side_classes.F, side_classes.C[:, 1]))
    _, argsort1 = torch.sort(sort_cols[:, 1], stable=True)
    _, argsort0 = torch.sort(sort_cols[argsort1, 0], stable=True)
    argsort = argsort1[argsort0]
    batch_idxs = side_classes.batch_indices[argsort]
    coords = side_classes.C[argsort]
    for i in range(side_idxs.shape[0] - 1):
        if batch_idxs[i] != batch_idxs[i + 1]:
            continue

        i_ = side_idxs[argsort[i]]
        j_ = side_idxs[argsort[i + 1]]
        if classes.F[i_] < 2:
            continue
        
        dist_thresh = dist_thresh_nonmolar if classes.F[j_] < 5 else dist_thresh_molar
        dist = torch.sqrt(torch.sum((coords[i, :2] - coords[i + 1, :2])**2))
        dist_offset = classes.F[j_] - classes.F[i_]
        if dist / dist_thresh < 1 + dist_offset:
            continue
        
        classes.F[j_] = classes.F[i_] + (dist / dist_thresh).long()

    # add third molar if three molars are present on one side
    if (classes.F[side_idxs] >= 5).sum() == 3:
        m3_idx = classes.C[classes.F >= 5, 1].argmax()
        classes.F[torch.nonzero(classes.F >= 5)[m3_idx, 0]] = 7        

    return classes


class FullNet(pl.LightningModule):
    def __init__(
        self,
        instseg: Dict[str, Any],
        proposal_points: int,
        dbscan_cfg: dict[str, Any],
        **kwargs,
    ) -> None:
        super().__init__()
        
        # instance segmentation stage
        ckpt = instseg.pop('checkpoint_path')
        self.instances_model = nn.StratifiedTransformer(
            in_channels=kwargs['in_channels'],
            out_channels=[6, 1, None],
            **instseg,
        )
        self.load_ckpt(self.instances_model, ckpt)

        self.identify_model = nn.MaskedAveragePooling(
            num_features=self.instances_model.out_channels[-1],
            out_channels=kwargs['num_classes'],
        )
        self.load_ckpt(self.identify_model, ckpt)
        
        self.gen_proposals = T.GenerateProposals(proposal_points, max_proposals=32)
        self.dbscan_cfg = dbscan_cfg
        from teethland.data.datasets import TeethLandDataset
        self.landmark_class2label = {
            v: k for k, v in TeethLandDataset.landmark_classes.items()
        }

    def load_ckpt(self, model, ckpt: str):
        state_dict = model.state_dict()
        if ckpt:
            ckpt = torch.load(ckpt)['state_dict']
            ckpt = {k.split('.', 1)[1]: v for k, v in ckpt.items()}
            ckpt = {k: v for k, v in ckpt.items() if k in state_dict}
            model.load_state_dict(ckpt)
            model.requires_grad_(False)

    def instances_stage(
        self,
        x: PointTensor,
    ) -> Tuple[PointTensor, PointTensor]:
        # downsample
        x_down = x[x.cache['instseg_downsample_idxs']]
        
        # forward pass
        _, (spatial_embeds, seeds, _) = self.instances_model(x_down)

        # cluster
        offsets = spatial_embeds.new_tensor(features=spatial_embeds.F[:, :3])
        sigmas = spatial_embeds.new_tensor(features=spatial_embeds.F[:, 3:])
        clusters = learned_region_cluster(
            offsets, sigmas, seeds,
        )

        # determine instance centroids
        centroids = scatter_mean(
            src=clusters.C[clusters.F >= 0],
            index=clusters.F[clusters.F >= 0],
            dim=0,
        )
        centroids = PointTensor(coordinates=centroids)
        
        # rotate intra-oral scan
        affine = determine_rot_matrix(centroids)
        coords_rot = x.C @ affine[:3, :3].T
        normals_rot = x.F[:, 3:] @ affine[:3, :3].T
        x_rot = x.new_tensor(
            coordinates=coords_rot,
            features=torch.column_stack((coords_rot, normals_rot)),
        )
        x_rot.cache = x.cache
        x_rot_down = x_rot[x.cache['instseg_downsample_idxs']]

        # second pass
        _, (spatial_embeds, seeds, features) = self.instances_model(x_rot_down)

        # cluster
        offsets = spatial_embeds.new_tensor(features=spatial_embeds.F[:, :3])
        sigmas = spatial_embeds.new_tensor(features=spatial_embeds.F[:, 3:])
        clusters = learned_region_cluster(
            offsets, sigmas, seeds,
        )

        # determine FDI number on rotated scan
        _, classes = self.identify_model(features, clusters)
        classes = classes.new_tensor(features=classes.F.argmax(-1))
        labels = teeth_classes_to_labels(classes, x.cache["is_lower"])
        labels.cache['rot_matrix'] = affine

        # interpolate clusters back to original scan
        instances = clusters.interpolate(x_rot)

        return x_rot, instances, labels

    def forward(
        self,
        x: PointTensor,
    ) -> Tuple[PointTensor, PointTensor, PointTensor]:
        # stage 1
        x, instances, labels = self.instances_stage(x)
        return instances, labels
    
    
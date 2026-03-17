import torch

def collate_downsample(
    point_counts,
    downsample_idxs,
    downsample_counts,
):
    point_counts = torch.stack(point_counts)
    downsample_idxs = torch.cat(downsample_idxs)
    downsample_counts = torch.stack(downsample_counts)
    batch_offsets = point_counts.cumsum(dim=-1) - point_counts
    batch_offsets = batch_offsets.repeat_interleave(downsample_counts)
    downsample_idxs += batch_offsets
    
    return downsample_idxs
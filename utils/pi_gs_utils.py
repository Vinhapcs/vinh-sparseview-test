import torch
import torch.nn.functional as F
from gaussian_renderer import render

def render_depth_map(cam, gaussians, pipe, background):
    render_pkg = render(cam, gaussians, pipe, background)
    vis_mask = render_pkg["visibility_filter"].view(-1)
    
    if vis_mask.sum() == 0:
        return torch.zeros((cam.image_height, cam.image_width), device="cuda"), render_pkg
        
    xyz_vis = gaussians.get_xyz[vis_mask]
    pts_homo = torch.cat([xyz_vis, torch.ones_like(xyz_vis[:, :1])], dim=1)
    
    z_view = (pts_homo @ cam.world_view_transform)[:, 2]
    z_max = z_view.max().clamp(min=1e-6)
    
    depth_color = torch.zeros((gaussians.get_xyz.shape[0], 3), device="cuda")
    depth_color[vis_mask] = (z_view / z_max).unsqueeze(1).expand(-1, 3)
    
    depth_pkg = render(cam, gaussians, pipe, torch.zeros(3, device="cuda"), override_color=depth_color)
    rendered_depth = depth_pkg["render"][0] * z_max 
    
    return rendered_depth, render_pkg

def confidence_aware_pearson_loss(pred, target, conf):
    sum_conf = torch.sum(conf) + 1e-6
    mu_pred = torch.sum(conf * pred) / sum_conf
    mu_target = torch.sum(conf * target) / sum_conf
    
    pred_c = pred - mu_pred
    target_c = target - mu_target
    
    cov = torch.sum(conf * pred_c * target_c)
    var_pred = torch.sum(conf * (pred_c ** 2))
    var_target = torch.sum(conf * (target_c ** 2))
    
    std = torch.sqrt(var_pred * var_target) + 1e-6
    pearson_correlation = cov / std
    return 1.0 - pearson_correlation
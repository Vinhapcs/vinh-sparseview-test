import math
import torch
import torch.nn.functional as F
from gaussian_renderer import render
import copy


# ---------------------------------------------------------------------------
# Quaternion → Rotation matrix  (N, 4) wxyz → (N, 3, 3)
# Using the standard closed-form formula; avoids any external dependency.
# ---------------------------------------------------------------------------
def _quat_to_rotmat(q):
    """Convert unit quaternions (N, 4) in (w, x, y, z) order to (N, 3, 3)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # Normalise defensively
    n = (w*w + x*x + y*y + z*z).clamp(min=1e-10).rsqrt()
    w, x, y, z = w*n, x*n, y*n, z*n

    R = torch.stack([
        1 - 2*(y*y + z*z),   2*(x*y - w*z),       2*(x*z + w*y),
            2*(x*y + w*z),   1 - 2*(x*x + z*z),   2*(y*z - w*x),
            2*(x*z - w*y),       2*(y*z + w*x),   1 - 2*(x*x + y*y),
    ], dim=-1).view(-1, 3, 3)                                # (N, 3, 3)
    return R


def render_pgsr_depth_normal(cam, gaussians, pipe, background, drop_opacity=None):
    N_pts = gaussians.get_xyz.shape[0]
    
    # 1. Trích xuất thuộc tính Hạt:
    S = gaussians.get_scaling
    R = _quat_to_rotmat(gaussians.get_rotation)
    
    # 2. Xác định Vector Pháp tuyến (Normal):
    min_scales, min_indices = torch.min(S, dim=1)
    min_axis_exp = min_indices[:, None, None].expand(N_pts, 3, 1)
    n_world = R.gather(2, min_axis_exp).squeeze(-1)
    
    view_dir = gaussians.get_xyz - cam.camera_center
    dot_prod = torch.sum(n_world * view_dir, dim=-1, keepdim=True)
    n_world = torch.where(dot_prod > 0, -n_world, n_world)
    
    R_cam = cam.world_view_transform[:3, :3]
    n_cam = n_world @ R_cam
    n_cam = F.normalize(n_cam, dim=1, eps=1e-6)
    
    # 3. Tính Khoảng cách Mặt phẳng (Plane Distance):
    pts_homo = torch.cat([gaussians.get_xyz, torch.ones_like(gaussians.get_xyz[:, :1])], dim=1)
    xyz_cam = (pts_homo @ cam.world_view_transform)[:, :3]
    d_cam = torch.sum(xyz_cam * n_cam, dim=-1).abs()
    
    # 4. Render 2 Bản đồ (Normal Map và Distance Map):
    color_normal = n_cam * 0.5 + 0.5
    d_max = d_cam.max().clamp(min=1e-6)
    color_dist = (d_cam / d_max).unsqueeze(1).expand(-1, 3)
    
    # For normal map, empty background MUST be 0.5 (which maps to 0 normal vector) 
    # to avoid biasing semi-transparent regions to (-1, -1, -1) normal
    normal_pkg = render(cam, gaussians, pipe, torch.full((3,), 0.5, device="cuda"), override_color=color_normal, override_opacity=drop_opacity)
    dist_pkg = render(cam, gaussians, pipe, torch.zeros(3, device="cuda"), override_color=color_dist, override_opacity=drop_opacity)
    
    rendered_normal_raw = normal_pkg["render"]
    rendered_dist_raw = dist_pkg["render"]
    
    # 5. Tính Unbiased Depth:
    N_map = rendered_normal_raw * 2.0 - 1.0
    N_map = F.normalize(N_map, dim=0, eps=1e-6)
    D_map = rendered_dist_raw[0] * d_max
    
    H, W = cam.image_height, cam.image_width
    u, v = torch.meshgrid(
        torch.arange(W, device="cuda").float() + 0.5,
        torch.arange(H, device="cuda").float() + 0.5,
        indexing='xy'
    )
    x = (2.0 * u / W - 1.0) * math.tan(cam.FoVx / 2.0)
    y = (2.0 * v / H - 1.0) * math.tan(cam.FoVy / 2.0)
    V_map = torch.stack([x, y, torch.ones_like(x)], dim=0)
    
    denom = torch.abs(torch.sum(N_map * V_map, dim=0)).clamp(min=1e-6)
    unbiased_depth = D_map / denom
    
    # 6. Trả về 3 giá trị
    return unbiased_depth, N_map, min_scales


def confidence_aware_loss(pred, target, conf, loss_type="pearson"):
    conf = conf.clamp(min=0.0)
    
    if loss_type == "pearson":
        sum_conf = conf.sum() + 1e-6
        mu_pred = (conf * pred).sum() / sum_conf
        mu_target = (conf * target).sum() / sum_conf
        
        pred_c = pred - mu_pred
        target_c = target - mu_target
        
        cov = (conf * pred_c * target_c).sum() / sum_conf
        var_pred = (conf * pred_c ** 2).sum() / sum_conf
        var_tgt = (conf * target_c ** 2).sum() / sum_conf
        
        eps = 1e-3
        eps_abs = 1e-6
        std_pred = torch.sqrt(var_pred.clamp(min=eps ** 2))
        std_tgt = torch.sqrt(var_tgt.clamp(min=eps ** 2))
        std = std_pred * std_tgt + eps_abs
        
        pearson_correlation = cov / std
        return (1.0 - pearson_correlation).clamp(0.0, 2.0)
        
    elif loss_type == "cosine":
        conf = conf.squeeze(0) if conf.dim() == 3 else conf
        cosine_error = (1.0 - F.cosine_similarity(pred, target, dim=0)).clamp(0.0, 2.0)
        weighted_error = cosine_error * conf
        return weighted_error.sum() / (conf.sum() + 1e-6)
    
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

def get_jittered_camera(cam, epsilon=0.005):
    """
    Tạo một camera ảo rung lắc bằng cách xê dịch camera_center.
    """
    jittered_cam = copy.deepcopy(cam)
    noise = (torch.rand(3, device="cuda") - 0.5) * 2.0 * epsilon
    jittered_cam.camera_center = cam.camera_center + noise
    
    R = cam.world_view_transform[:3, :3]
    T_new = cam.world_view_transform[3, :3] - torch.matmul(noise, R)
    
    jittered_cam.world_view_transform[3, :3] = T_new
    jittered_cam.full_proj_transform = jittered_cam.world_view_transform.unsqueeze(0).bmm(jittered_cam.projection_matrix.unsqueeze(0)).squeeze(0)
    
    return jittered_cam

def tv_loss(image):
    """
    Tính Total Variation Loss để làm mượt ảnh dự đoán.
    image shape: (C, H, W)
    """
    h_tv = torch.mean(torch.abs(image[:, 1:, :] - image[:, :-1, :]))
    w_tv = torch.mean(torch.abs(image[:, :, 1:] - image[:, :, :-1]))
    return h_tv + w_tv
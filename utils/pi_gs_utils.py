import torch
import torch.nn.functional as F
from gaussian_renderer import render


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


def render_depth_map(cam, gaussians, pipe, background, existing_render_pkg=None,
                     drop_opacity=None):
    """
    Compute a rendered depth map for `cam` using the alpha-compositing trick:
    encode each Gaussian's view-space depth as a "colour", render, then decode.

    Args:
        cam: Camera object with `world_view_transform` stored in row-vector /
             column-major convention, i.e. transforms are applied as
             `pts_homo @ cam.world_view_transform`.
        gaussians: GaussianModel instance.
        pipe: Pipeline parameters.
        background: Background colour tensor (3,).
        existing_render_pkg (optional): A render package already produced for
            this camera during the current iteration.  When provided the
            `visibility_filter` is read from it, **eliminating one redundant
            render call**.
        drop_opacity (optional): Pre-dropped opacity tensor (N, 1) produced
            by the RGB render pass.  **Must** be passed during training so
            that the depth render uses the *same* DropGaussian mask as the
            RGB render, keeping both losses consistent.  When None the
            unmodified Gaussian opacity is used (inference / no-dropout case).

    Returns:
        rendered_depth (H, W): depth values in world-scale units.
        render_pkg: the render package used to obtain visibility_filter
                    (either `existing_render_pkg` or a freshly produced one).

    Notes on world_view_transform convention:
        In 3DGS, `world_view_transform` is a 4×4 matrix stored in row-vector
        (column-major) layout.  The correct transform for a world-space
        homogeneous point `p` into camera space is::

            p_cam = pts_homo @ world_view_transform   # shape (N, 4)

        Column index 2 of the result is the z (depth) axis.  In 3DGS's
        camera convention, points **in front of** the camera have **positive**
        z values.  We take the absolute value before clamping to stay safe
        against any edge cases where the convention may differ per dataset.
    """
    # ------------------------------------------------------------------ #
    # 1.  Obtain visibility information (reuse existing package if given). #
    # ------------------------------------------------------------------ #
    if existing_render_pkg is not None:
        render_pkg = existing_render_pkg
    else:
        render_pkg = render(cam, gaussians, pipe, background)

    vis_mask = render_pkg["visibility_filter"].view(-1)

    if vis_mask.sum() == 0:
        return torch.zeros(
            (cam.image_height, cam.image_width), device="cuda"
        ), render_pkg

    # ------------------------------------------------------------------ #
    # 2.  Compute view-space depth for every visible Gaussian.            #
    #                                                                      #
    #     world_view_transform is stored in row-vector layout, so:        #
    #       pts_homo @ W  →  camera-space coords                          #
    #     Column index 2 is the z (depth) axis.                           #
    #                                                                      #
    #     Safety: take abs() before clamping so that datasets where the   #
    #     camera looks along the -z axis (giving negative raw z) are      #
    #     handled correctly instead of being clipped to 1e-6 (flat depth).#
    # ------------------------------------------------------------------ #
    xyz_vis = gaussians.get_xyz[vis_mask]                              # (N_vis, 3)
    pts_homo = torch.cat(
        [xyz_vis, torch.ones_like(xyz_vis[:, :1])], dim=1
    )                                                                   # (N_vis, 4)

    # pts_homo @ W  →  camera-space coords  (row-vector convention)
    z_view = (pts_homo @ cam.world_view_transform)[:, 2]              # (N_vis,)

    # Take absolute value first, then clamp to a safe positive value.
    # This correctly handles both +z-forward and -z-forward camera conventions.
    z_view = z_view.abs().clamp(min=1e-6)
    z_max = z_view.max().clamp(min=1e-6)

    # ------------------------------------------------------------------ #
    # 3.  Encode depth as colour and render.                             #
    #                                                                      #
    #     CRITICAL: reuse the same DropGaussian dropout mask from the     #
    #     RGB render pass by passing `drop_opacity` as the opacity        #
    #     override.  This ensures the depth loss and the RGB loss act on  #
    #     the *same* subset of Gaussians — preventing the contradictory   #
    #     gradients that arose when depth saw all Gaussians while RGB saw  #
    #     only the surviving ones.                                         #
    # ------------------------------------------------------------------ #
    depth_color = torch.zeros(
        (gaussians.get_xyz.shape[0], 3), device="cuda"
    )
    depth_color[vis_mask] = (z_view / z_max).unsqueeze(1).expand(-1, 3)

    depth_pkg = render(
        cam, gaussians, pipe,
        torch.zeros(3, device="cuda"),
        override_color=depth_color,
        override_opacity=drop_opacity,  # same mask as RGB render
    )
    rendered_depth = depth_pkg["render"][0] * z_max                    # decode

    return rendered_depth, render_pkg


def confidence_aware_pearson_loss(pred, target, conf):
    """
    Confidence-weighted Pearson Correlation Loss.

    Loss = 1 - r_w,  where r_w is the weighted Pearson correlation between
    `pred` and `target` using `conf` as per-pixel weights.

    Robustness improvements over the naive implementation:

    1. **conf clamped to [0, ∞)**: prevents NaN from sqrt of negative
       numbers that could arise from bilinear interpolation of confidence
       maps producing slightly negative values.

    2. **Per-signal std clamping** (key fix for early training):
       Instead of clamping the *product* ``var_pred * var_tgt``, we clamp
       each variance independently before taking its square root::

           std_pred = sqrt(var_pred.clamp(min=eps²))
           std_tgt  = sqrt(var_tgt.clamp(min=eps²))
           std = std_pred * std_tgt + eps_abs

       When ``var_pred ≈ 0`` (rendered depth is nearly flat, common in the
       first few hundred iterations), the old formulation clamps the product
       which still allowed ``cov / std`` to blow up if ``var_tgt`` is large.
       Per-signal clamping guarantees ``std >= eps²`` regardless of the
       other variance, eliminating gradient explosions.

    3. **Loss clamped to [0, 2]**: the valid mathematical range of
       (1 - Pearson), absorbing any remaining numerical overshoot.
    """
    # 1. Ensure confidence weights are non-negative.
    conf = conf.clamp(min=0.0)

    sum_conf = conf.sum() + 1e-6

    # Confidence-weighted means.
    mu_pred   = (conf * pred).sum()   / sum_conf
    mu_target = (conf * target).sum() / sum_conf

    pred_c   = pred   - mu_pred
    target_c = target - mu_target

    # Confidence-weighted covariance and variances.
    cov      = (conf * pred_c * target_c).sum()
    var_pred = (conf * pred_c  ** 2).sum()
    var_tgt  = (conf * target_c ** 2).sum()

    # 2. Per-signal std clamping: clamp each variance individually so that
    #    var_pred ≈ 0 (flat rendered depth) cannot cause gradient explosion
    #    even when var_tgt is large.
    eps = 1e-3          # floor for each std  (eps² = 1e-6)
    eps_abs = 1e-6      # additive floor for the final product
    std_pred = torch.sqrt(var_pred.clamp(min=eps ** 2))
    std_tgt  = torch.sqrt(var_tgt.clamp(min=eps ** 2))
    std = std_pred * std_tgt + eps_abs

    pearson_correlation = cov / std

    # 3. Clamp to the valid mathematical range to absorb any numerical overshoot.
    loss = (1.0 - pearson_correlation).clamp(0.0, 2.0)
    return loss


# ===========================================================================
# Normal-map rendering & loss
# ===========================================================================

def render_normal_map(cam, gaussians, pipe, background, drop_opacity=None):
    """
    Render a surface-normal map by alpha-compositing each Gaussian's
    geometric normal, encoded as an RGB colour.

    Normal estimation strategy
    --------------------------
    Each 3DGS Gaussian is a thin disc whose *thickness* direction is the
    axis with the **smallest scale**.  That axis of the rotation matrix is
    the best estimate of the local surface normal in world space.

    Steps
    -----
    1. Convert quaternion rotations → 3×3 rotation matrices.
    2. Identify the minimum-scale axis index per Gaussian.
    3. Pick the corresponding column of the rotation matrix → n_world (N, 3).
    4. Transform to camera space: n_cam = n_world @ R_cam  (row-vector layout).
    5. Normalise and flip normals that point *away* from the camera so all
       rendered normals face toward the viewer (resolves 180° sign ambiguity).
    6. Map [-1, 1] → [0, 1] and alpha-composite via ``override_color``.
    7. Decode rendered image back to [-1, 1] → rendered_normal (3, H, W).

    Args:
        cam         : Camera with ``world_view_transform`` (4, 4) row-major.
        gaussians   : GaussianModel.
        pipe        : Pipeline params.
        background  : Background colour tensor (3,).
        drop_opacity: Pre-dropped opacity (N, 1) from the RGB render pass.
                      Pass this during training to keep all three losses on
                      the same DropGaussian mask.

    Returns:
        rendered_normal (3, H, W) in camera space, values in [-1, 1].
    """
    N = gaussians.get_xyz.shape[0]

    # ------------------------------------------------------------------
    # 1. Rotation matrices from quaternions  (N, 3, 3)
    # ------------------------------------------------------------------
    quats = gaussians.get_rotation          # (N, 4)  w, x, y, z
    R_gs  = _quat_to_rotmat(quats)          # (N, 3, 3) – columns are local axes

    # ------------------------------------------------------------------
    # 2. Smallest-scale axis → surface normal in world space  (N, 3)
    # ------------------------------------------------------------------
    scales     = gaussians.get_scaling      # (N, 3)
    min_axis   = scales.argmin(dim=1)       # (N,)  index ∈ {0, 1, 2}

    # Gather the corresponding column of R_gs for each Gaussian.
    # R_gs[:, :, k] is the k-th local axis in world space.
    min_axis_exp = min_axis[:, None, None].expand(N, 3, 1)   # (N, 3, 1)
    n_world = R_gs.gather(2, min_axis_exp).squeeze(-1)        # (N, 3)

    # ------------------------------------------------------------------
    # 3. World → Camera space  (row-vector layout)
    #    world_view_transform is (4, 4); upper-left (3, 3) is the rotation.
    #    n_cam = n_world @ R_cam   (operates on row vectors)
    # ------------------------------------------------------------------
    R_cam  = cam.world_view_transform[:3, :3]                 # (3, 3)
    n_cam  = n_world @ R_cam                                  # (N, 3)

    # ------------------------------------------------------------------
    # 4. Normalise + resolve 180° sign ambiguity
    #    Normals must face the camera (negative z in 3DGS's camera space
    #    where the camera looks along +z).  Flip those that don't.
    # ------------------------------------------------------------------
    n_cam = F.normalize(n_cam, dim=1, eps=1e-6)

    # In 3DGS camera convention, z > 0 means "in front of camera".
    # A surface normal pointing toward the viewer has z < 0 in cam space
    # (it points back along the viewing ray). Flip where z > 0.
    flip_mask = (n_cam[:, 2] > 0).float().unsqueeze(1)       # (N, 1)
    n_cam = n_cam * (1.0 - 2.0 * flip_mask)                  # flip z>0 normals

    # ------------------------------------------------------------------
    # 5. Encode [-1, 1] → [0, 1] for the rasterizer
    # ------------------------------------------------------------------
    normal_rgb = 0.5 * n_cam + 0.5                            # (N, 3)

    # ------------------------------------------------------------------
    # 6. Alpha-composite via override_color (black background → decode cleanly)
    # ------------------------------------------------------------------
    normal_pkg = render(
        cam, gaussians, pipe,
        torch.zeros(3, device="cuda"),
        override_color=normal_rgb,
        override_opacity=drop_opacity,   # same DropGaussian mask as RGB render
    )

    # ------------------------------------------------------------------
    # 7. Decode [0, 1] → [-1, 1]
    # ------------------------------------------------------------------
    rendered_normal = normal_pkg["render"] * 2.0 - 1.0        # (3, H, W)

    # Re-normalise per-pixel (alpha-blending can slightly de-normalise).
    rendered_normal = F.normalize(rendered_normal, dim=0, eps=1e-6)

    return rendered_normal


def confidence_aware_normal_loss(pred_normal, gt_normal, conf):
    """
    Confidence-weighted cosine-similarity loss between two normal maps.

    Args:
        pred_normal : (3, H, W) rendered normals in [-1, 1] (camera space).
        gt_normal   : (3, H, W) Omnidata normals in [-1, 1] (camera space).
        conf        : (H, W) or (1, H, W) MASt3R confidence weights ≥ 0.

    Returns:
        Scalar loss in [0, 1].  0 = perfect alignment, 1 = orthogonal.

    Implementation notes
    --------------------
    * ``F.cosine_similarity`` with ``dim=0`` treats the channel axis as the
      vector dimension, producing an (H, W) similarity map in [-1, 1].
    * (1 - cos) ∈ [0, 2]; clamping to [0, 1] keeps the loss well-scaled
      relative to the RGB losses.
    * Using confidence as a *weight* (not a hard mask) lets high-confidence
      regions dominate without discarding borderline pixels entirely.
    """
    conf = conf.squeeze(0).clamp(min=0.0)            # → (H, W)

    # Per-pixel cosine error in [0, 2]; clamp to [0, 1] for stability.
    cosine_error = (
        1.0 - F.cosine_similarity(pred_normal, gt_normal, dim=0)
    ).clamp(0.0, 1.0)                                # (H, W)

    weighted_error = cosine_error * conf             # (H, W)
    return weighted_error.sum() / (conf.sum() + 1e-6)
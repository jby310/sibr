import matplotlib.pyplot as plt
import numpy as np
import torch
from plyfile import PlyData
from torch import nn
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396
]
C3 = [
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435
]
C4 = [
    2.5033429417967046,
    -1.7701307697799304,
    0.9461746957575601,
    -0.6690465435572892,
    0.10578554691520431,
    -0.6690465435572892,
    0.47308734787878004,
    -1.7701307697799304,
    0.6258357354491761,
]   

def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0, use_ts=False):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    
    if use_ts: # 应用缩放和平移修正
        C2W = np.linalg.inv(Rt)
        cam_center = C2W[:3, 3]
        cam_center = (cam_center + translate) * scale 
        C2W[:3, 3] = cam_center
        Rt = np.linalg.inv(C2W)
    return np.float32(Rt)

def getProjectionMatrix(znear, zfar, tanHalfFovX, tanHalfFovY):
    # 这里假设视锥体是对称的（即 left = -right 且 bottom = -top）
    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 1 / tanHalfFovX
    P[1, 1] = 1 / tanHalfFovY
    P[0, 2] = 0
    P[1, 2] = 0
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def eval_sh(deg, sh, dirs):
    """
    Evaluate spherical harmonics at unit directions
    using hardcoded SH polynomials.
    Works with torch/np/jnp.
    ... Can be 0 or more batch dimensions.
    Args:
        deg: int SH deg. Currently, 0-3 supported
        sh: jnp.ndarray SH coeffs [..., C, (deg + 1) ** 2]
        dirs: jnp.ndarray unit directions [..., 3]
    Returns:
        [..., C]
    """
    assert deg <= 4 and deg >= 0
    coeff = (deg + 1) ** 2
    assert sh.shape[-1] >= coeff

    result = C0 * sh[..., 0]
    if deg > 0:
        x, y, z = dirs[..., 0:1], dirs[..., 1:2], dirs[..., 2:3]
        result = (result -
                C1 * y * sh[..., 1] +
                C1 * z * sh[..., 2] -
                C1 * x * sh[..., 3])

        if deg > 1:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = (result +
                    C2[0] * xy * sh[..., 4] +
                    C2[1] * yz * sh[..., 5] +
                    C2[2] * (2.0 * zz - xx - yy) * sh[..., 6] +
                    C2[3] * xz * sh[..., 7] +
                    C2[4] * (xx - yy) * sh[..., 8])

            if deg > 2:
                result = (result +
                C3[0] * y * (3 * xx - yy) * sh[..., 9] +
                C3[1] * xy * z * sh[..., 10] +
                C3[2] * y * (4 * zz - xx - yy)* sh[..., 11] +
                C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[..., 12] +
                C3[4] * x * (4 * zz - xx - yy) * sh[..., 13] +
                C3[5] * z * (xx - yy) * sh[..., 14] +
                C3[6] * x * (xx - 3 * yy) * sh[..., 15])

                if deg > 3:
                    result = (result + C4[0] * xy * (xx - yy) * sh[..., 16] +
                            C4[1] * yz * (3 * xx - yy) * sh[..., 17] +
                            C4[2] * xy * (7 * zz - 1) * sh[..., 18] +
                            C4[3] * yz * (7 * zz - 3) * sh[..., 19] +
                            C4[4] * (zz * (35 * zz - 30) + 3) * sh[..., 20] +
                            C4[5] * xz * (7 * zz - 3) * sh[..., 21] +
                            C4[6] * (xx - yy) * (7 * zz - 1) * sh[..., 22] +
                            C4[7] * xz * (xx - 3 * yy) * sh[..., 23] +
                            C4[8] * (xx * (xx - 3 * yy) - yy * (3 * xx - yy)) * sh[..., 24])
    return result
    
def render(image_height, image_width, tanfovx, tanfovy, bg_color, world_view_transform, full_proj_transform, camera_center, means3D, 
           means2D, shs, colors_precomp, opacity, scales, rotations, screenspace_points, scaling_modifier = 1.0, active_sh_degree=3):
    
    raster_settings = GaussianRasterizationSettings(
            image_height=int(image_height),
            image_width=int(image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=bg_color,
            scale_modifier=scaling_modifier,
            viewmatrix=world_view_transform,
            projmatrix=full_proj_transform,
            sh_degree=active_sh_degree,
            campos=camera_center,
            prefiltered=False,
            debug=False,
            antialiasing=False
        )
        
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    
    rendered_image, radii, depth_image = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs, # shs 和 colors_precomp只需要取一个
        colors_precomp = None,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = None
    )
    rendered_image = rendered_image.clamp(0, 1)
    out = {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii,
        "depth" : depth_image
    }
    
    return out
    
def get_precomputed_gs(plydata, max_sh_degree = 3, camera_center=None):
    xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                    np.asarray(plydata.elements[0]["y"]),
                    np.asarray(plydata.elements[0]["z"])),  axis=1)
    means3D = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
    screenspace_points = torch.zeros_like(means3D, dtype=means3D.dtype, requires_grad=True, device="cuda") + 0
    means2D = screenspace_points.retain_grad()
    features_dc = np.zeros((xyz.shape[0], 3, 1))
    features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
    features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
    features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])
    features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
    extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
    extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
    features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
    for idx, attr_name in enumerate(extra_f_names):
        features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
    features_extra = features_extra.reshape((features_extra.shape[0], 3, (max_sh_degree + 1) ** 2 - 1)) # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
    features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
    shs = torch.cat((features_dc, features_rest), dim=1)
    # shs_view = shs.transpose(1, 2).view(-1, 3, (max_sh_degree+1)**2) # 转换为“批量像素 × 3 通道 × SH 基函数数量” 的格式
    # dir_pp = (means3D - camera_center.repeat(shs.shape[0], 1))
    # dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
    # sh2rgb = eval_sh(max_sh_degree, shs_view, dir_pp_normalized)
    # colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
    opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]
    _opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
    opacity = torch.sigmoid(_opacity)
    scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
    scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
    scales = np.zeros((xyz.shape[0], len(scale_names)))
    for idx, attr_name in enumerate(scale_names):
        scales[:, idx] = np.asarray(plydata.elements[0][attr_name])
    rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
    rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
    rots = np.zeros((xyz.shape[0], len(rot_names)))
    _scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
    scales = torch.exp(_scaling)
    _rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))
    rotations = torch.nn.functional.normalize(_rotation)
    out = {
        "means3D": means3D,
        "means2D": means2D,
        "shs": shs,
        "colors_precomp": None, # 一般无需预计算视角颜色
        "opacity": opacity,
        "scales": scales,
        "rotations": rotations,
        "screenspace_points": screenspace_points
    }
    return out

def get_precomputed_gs_from_file(file_path, max_sh_degree = 3, camera_center=None):
    plydata = PlyData.read(file_path)
    return get_precomputed_gs(plydata, max_sh_degree, camera_center)

def get_camera_view(scene):
    C, H, W = scene['images'][0].shape
    fx = scene['viewpoint_cameras']['intrinsics'][0][0][0]
    fy = scene['viewpoint_cameras']['intrinsics'][0][1][1]
    R = scene['viewpoint_cameras']['poses'][0][:3,:3].numpy()
    T = scene['viewpoint_cameras']['poses'][0][:3,3].numpy()
    tanfovx, tanfovy = W/(2*fx), H/(2*fy)
    bg_color = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda") # 黑色背景
    world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
    projection_matrix = getProjectionMatrix(znear=0.01, zfar=100.0, tanHalfFovX=tanfovx, tanHalfFovY=tanfovy).transpose(0,1).cuda()
    full_proj_transform = (world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
    camera_center = world_view_transform.inverse()[3, :3]
    camera_view_params = {
        "camera_center": camera_center,
        "world_view_transform": world_view_transform,
        "full_proj_transform": full_proj_transform,
        "bg_color": bg_color,
        "tanfovx": tanfovx,
        "tanfovy": tanfovy,
        "image_height": H,
        "image_width": W
    }
    return camera_view_params

def get_view_render_pic(camera_view_params, pre_computed_gs):
    render_pkg = render(**camera_view_params, **pre_computed_gs)
    image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
    return image.detach().cpu().permute(1, 2, 0).numpy() # torch.Size([3, 720, 1280])
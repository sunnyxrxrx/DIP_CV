#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Implement:
1) DoG keypoint detection (Gaussian pyramid + DoG + 3x3x3 extrema + contrast + edge suppression)
2) Orientation assignment (36-bin, Gaussian-weighted)
3) 128-D descriptor (4x4 cells x 8 bins, tri-linear interpolation, normalize -> clamp -> renormalize)

Only use: numpy, cv2
"""

from typing import List, Tuple
import numpy as np
import cv2 as cv

Keypoint = Tuple[float, float, float]                 # (x, y, sigma)
OrientedKeypoint = Tuple[float, float, float, float]  # (x, y, sigma, theta)

# ----------------------------
# Utilities
# ----------------------------
def to_gray_float01(image: np.ndarray) -> np.ndarray:
    """Convert to grayscale float32 in [0,1]."""
    if image.ndim == 3:
        image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    img = image.astype(np.float32)
    if img.max() > 1.0:
        img /= 255.0
    return img

def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """OpenCV Gaussian blur with sigma; ksize=(0,0) lets cv choose size."""
    return cv.GaussianBlur(img, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv.BORDER_REPLICATE)

def gradient(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mag, ori in [0, 2pi)) using Sobel."""
    gx = cv.Sobel(img, cv.CV_32F, 1, 0, ksize=1)
    gy = cv.Sobel(img, cv.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ori = np.mod(np.arctan2(gy, gx), 2.0 * np.pi)
    return mag, ori
# ----------------------------
# 0) Build Gaussian pyramid & DoG
# ----------------------------
def build_gaussian_pyramid(
    image: np.ndarray,
    sigma_base: float = 1.6,
    num_octaves: int = 4,
    num_scales: int = 3
) -> Tuple[List[List[np.ndarray]], List[List[float]]]:
    """
    Return:
      gauss_pyr: list over octaves, each is list of Gaussian images (length s+3 recommended)
      sigmas:    list over octaves, each is list of absolute sigmas for corresponding images
    """
    k = 2 ** (1.0 / num_scales)
    length_i = num_scales + 3
    original_image = to_gray_float01(image)
    gauss_pyr = []
    sigmas = []
    for o in range(num_octaves):
        octave_gauss = []
        octave_sigma = []
        for i in range(length_i):
            sigma_global = sigma_base * (2 ** o) * (k ** i)
            # 每层从原图按绝对尺度平滑，再下采样
            g_full = gaussian_blur(original_image, sigma=sigma_global)
            g = g_full[::2**o, ::2**o]
            octave_gauss.append(g)
            octave_sigma.append(sigma_global)
        gauss_pyr.append(octave_gauss)
        sigmas.append(octave_sigma)
    return gauss_pyr, sigmas

    

def build_dog_pyramid(gauss_pyr: List[List[np.ndarray]]) -> List[List[np.ndarray]]:
    """DoG = G[i+1] - G[i] for each octave."""
    dog_pyr = []
    # 遍历每一个octave
    for octave_gauss in gauss_pyr:
        octave_dog = []
        # 相邻两张高斯图相减，长度减少1
        for i in range(len(octave_gauss) - 1):
            dog = octave_gauss[i+1] - octave_gauss[i]
            octave_dog.append(dog)
        dog_pyr.append(octave_dog)
    return dog_pyr
# ----------------------------
# 1) DoG keypoint detection
# ----------------------------
def detect_dog_keypoints(
    image: np.ndarray,
    sigma: float = 1.6,
    num_octaves: int = 4,
    num_scales: int = 3,
    contrast_thresh: float = 0.03,
    edge_r: float = 10.0
) -> List[Keypoint]:
    """
    Steps:
      - build Gaussian pyramid (s+3 images per octave)
      - DoG pyramid (s+2 per octave)
      - 3x3x3 extrema (skip border & top/bottom DoG layers)
      - contrast threshold on |DoG|
      - edge suppression via Hessian ratio test: (TrH)^2/detH < (r+1)^2/r, detH>0
    Return list of (x, y, sigma)
    """
    s = num_scales
    gauss_pyr, sigmas_pyr = build_gaussian_pyramid(image, sigma, num_octaves, num_scales)
    dog_pyr = build_dog_pyramid(gauss_pyr)

    keypoints = []
    ratio_thresh = (edge_r + 1.0) ** 2 / edge_r

    for o_idx, dog_oct in enumerate(dog_pyr):
        # dog_oct: [D0, D1, D2, ... D_{s+1}]总共s+2个image
        # 下标[1,s]中找
        for d_idx in range(1, len(dog_oct) - 1):
            D_curr = dog_oct[d_idx]
            D_up = dog_oct[d_idx + 1]
            D_down = dog_oct[d_idx - 1]
            H, W = D_curr.shape
            for y in range(1, H - 1):
                for x in range(1, W - 1):
                    val = D_curr[y, x]
                    
                    # contrast threshold on |DoG|
                    if abs(val) < contrast_thresh:
                        continue

                    # 3x3x3邻居中要是最值
                    cube = np.stack([
                        D_down[y-1:y+2, x-1:x+2],
                        D_curr[y-1:y+2, x-1:x+2],
                        D_up[y-1:y+2, x-1:x+2]
                    ])
                    neighbors = np.delete(cube.reshape(-1), 13)  # 排除中心自身
                    is_max = np.all(neighbors < val)
                    is_min = np.all(neighbors > val)
                    if not (is_max or is_min):
                        continue

                    # edge suppression via Hessian ratio test: (TrH)^2/detH < (r+1)^2/r, detH>0
                    Dxx = D_curr[y, x+1] + D_curr[y, x-1] - 2 * D_curr[y, x]
                    Dyy = D_curr[y+1, x] + D_curr[y-1, x] - 2 * D_curr[y, x]
                    Dxy = 0.25 * (D_curr[y+1, x+1] - D_curr[y+1, x-1] - D_curr[y-1, x+1] + D_curr[y-1, x-1])
                    # Hessian的迹和行列式
                    tr = Dxx + Dyy
                    det = Dxx * Dyy - Dxy * Dxy
                    if det <= 0:
                        continue
                    hess_ratio = (tr * tr) / det
                    if hess_ratio >= ratio_thresh:
                        continue

                    # 获取sigma
                    # DoG[d_idx] 来自 G[d_idx+1] - G[d_idx]
                    gauss_layer_idx = d_idx  # 用较低高斯层的 sigma 标记 DoG
                    global_sigma = sigmas_pyr[o_idx][gauss_layer_idx]

                    # 映射回原始坐标
                    scale_factor = 2 ** o_idx
                    orig_x = x * scale_factor
                    orig_y = y * scale_factor

                    keypoints.append((orig_x, orig_y, global_sigma))
    return keypoints

# ----------------------------
# 2) Orientation assignment
# ----------------------------
def compute_keypoint_orientation(
    image: np.ndarray,
    keypoints: List[Keypoint],
    sigma_ori_mul: float = 1.5,
    num_bins: int = 36
) -> List[OrientedKeypoint]:
    """
    For each (x,y,sigma):
      - window radius = round(3*sigma)
      - gradients weighted by Gaussian (sigma_ori = 1.5*sigma)
      - 36-bin histogram on [0,2pi); smooth; peaks >= 0.8*max create additional orientations
    Return (x, y, sigma, theta in radians)
    """
    
    oriented_kps =[]
    H, W = image.shape

    # 先算整张图梯度，中心差分
    dx = np.zeros_like(image)
    dy = np.zeros_like(image)
    dx[:, 1:-1] = (image[:, 2:] - image[:, :-2]) / 2.0
    dy[1:-1, :] = (image[2:, :] - image[:-2, :]) / 2.0

    # 梯度幅值、梯度角度 [0, 2pi)
    mag = np.sqrt(dx**2 + dy**2)
    ang = np.arctan2(dy, dx)
    ang[ang < 0] += 2 * np.pi

    bin_width = 2 * np.pi / num_bins
    peak_threshold_ratio = 0.8

    for kp in keypoints:
        kp_x = kp[0]
        kp_y = kp[1]
        sigma = kp[2]
        radius = int(np.round(3.0 * sigma))
        sigma_ori = sigma_ori_mul * sigma
        
        # 窗口边界，防止越界
        x0 = max(0, int(np.floor(kp_x - radius)))
        x1 = min(W - 1, int(np.ceil(kp_x + radius)))
        y0 = max(0, int(np.floor(kp_y - radius)))
        y1 = min(H - 1, int(np.ceil(kp_y + radius)))

        hist = np.zeros(num_bins, dtype=np.float32)

        # 遍历窗口内每个像素
        for yy in range(y0, y1 + 1):
            for xx in range(x0, x1 + 1):
                # 相对于关键点中心的偏移
                dx_win = xx - kp_x
                dy_win = yy - kp_y
                # 高斯权重：以kp为中心，sigma_ori
                gauss_weight = np.exp(-(dx_win**2 + dy_win**2) / (2 * sigma_ori**2))
                m = mag[yy, xx]
                a = ang[yy, xx]
                # 落到哪个bin
                bin_idx = int(np.floor(a / bin_width))
                bin_idx = np.clip(bin_idx, 0, num_bins - 1)
                hist[bin_idx] += gauss_weight * m

        # smooth：直方图平滑
        # 循环卷积 [1,4,1]/6 平滑 kernel
        def smooth_cyclic(h):
            h_smooth = h.copy()
            for _ in range(6):
                prev = np.roll(h, 1)
                nxt = np.roll(h, -1)
                h_smooth = (prev + 4 * h + nxt) / 6.0
                h = h_smooth
            return h
        hist = smooth_cyclic(hist)

        # 找所有峰：比左右邻居大，且>=0.8max_val
        max_h = hist.max()
        peak_thresh = max_h * peak_threshold_ratio
        for b in range(num_bins):
            left = hist[(b - 1) % num_bins]
            right = hist[(b + 1) % num_bins]
            val = hist[b]
            if val > left and val > right and val >= peak_thresh:
                # 用当前bin的中心角度
                theta = b * bin_width + bin_width / 2.0
                theta = np.mod(theta, 2 * np.pi)
                oriented_kps.append((kp_x,kp_y,sigma,theta))
    return oriented_kps

# ----------------------------
# 3) 128-D SIFT descriptor
# ----------------------------
def compute_sift_descriptor(
    image: np.ndarray,
    oriented_keypoints: List[OrientedKeypoint],
    grid_size: int = 4,
    bin_per_cell: int = 8
) -> np.ndarray:
    """
    For each (x, y, sigma, theta):
      - sample a 16x16 region scaled by sigma (do NOT rotate patch; rotate gradient by -theta)
      - Gaussian window over region
      - accumulate histograms with tri-linear interpolation (x,y within cells + orientation)
      - L2 normalize -> clamp 0.2 -> L2 normalize
    Return: (N, 128) float32
    """
    descs = []
    H, W = image.shape
    # 先算梯度
    dx = np.zeros_like(image)
    dy = np.zeros_like(image)
    dx[:, 1:-1] = (image[:, 2:] - image[:, :-2]) / 2.0
    dy[1:-1, :] = (image[2:, :] - image[:-2, :]) / 2.0
    mag = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx) 

    bin_ang_step = 2 * np.pi / bin_per_cell

    for kp in oriented_keypoints:
        kx = kp[0]
        ky = kp[1]
        sigma = kp[2]
        theta = kp[3]

        hist = np.zeros((grid_size, grid_size, bin_per_cell), dtype=np.float32)

        # u,v为相对关键点的坐标，往左右上下 -7.5,...,7.5
        # 只缩放，不旋转 patch
        for u_local in np.arange(16) - 7.5:
            for v_local in np.arange(16) - 7.5:
                # 局部uv -> 原图xy
                x_orig = kx + sigma * u_local
                y_orig = ky + sigma * v_local
                xi = int(np.round(x_orig))
                yi = int(np.round(y_orig))
                if xi < 0 or xi >= W or yi <0 or yi >= H:
                    continue

                m = mag[yi, xi]
                a = ang[yi, xi]
                # 减去关键点方向
                a_rot = a - theta
                a_rot = np.mod(a_rot, 2 * np.pi)

                # 高斯加权窗口，sigma=1.5*patch half
                gauss_sigma = 8 * 1.5
                w = np.exp(- (u_local**2 + v_local**2) / (2 * gauss_sigma**2))
                weight = w * m

                # 找到局部uv落在哪个cell
                cell_width = 16.0 / grid_size
                cell_u = (u_local + 8.0) / cell_width - 0.5
                cell_v = (v_local + 8.0) / cell_width - 0.5
                cell_a = a_rot / bin_ang_step

                # 三线性插值
                # 最终的iu，iv决定哪个cel，ia_mod决定这个cell的哪个bin
                # 对floor和ceil的iu=iu0,iu1, iv=iv0,iv1, ia=ia0,ia1都有权重 fu=du,1-du, fv=dv,1-dv, fa=da,1-da
                iu0 = int(np.floor(cell_u))
                iu1 = iu0 + 1
                iv0 = int(np.floor(cell_v))
                iv1 = iv0 + 1
                ia0 = int(np.floor(cell_a))
                ia1 = ia0 + 1

                du = cell_u - iu0
                dv = cell_v - iv0
                da = cell_a - ia0

                # clamp grid边界
                for iu in [iu0, iu1]:
                    if iu <0 or iu >= grid_size: continue
                    fu = du if iu == iu1 else (1.0 - du)
                    for iv in [iv0, iv1]:
                        if iv <0 or iv >= grid_size: continue
                        fv = dv if iv == iv1 else (1.0 - dv)
                        for ia in [ia0, ia1]:
                            ia_mod = ia % bin_per_cell
                            fa = da if ia == ia1 else (1.0 - da)
                            hist[iu, iv, ia_mod] += weight * fu * fv * fa

        # flatten: (4,4,8) → 128
        desc = hist.flatten()
        # L2 normalize
        norm = np.linalg.norm(desc)
        if norm > 1e-8:
            desc /= norm
        # clamp >0.2 to 0.2
        desc = np.clip(desc, None, 0.2)
        # normalize again
        norm2 = np.linalg.norm(desc)
        if norm2 > 1e-8:
            desc /= norm2
        descs.append(desc)

    if len(descs) == 0:
        return np.zeros((0, grid_size*grid_size*bin_per_cell), dtype=np.float32)
    return np.array(descs, dtype=np.float32)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, required=True)
    args = ap.parse_args()

    img0 = cv.imread(args.image, cv.IMREAD_GRAYSCALE)
    assert img0 is not None, "Failed to load image"
    img = to_gray_float01(img0)

    # 1) keypoints
    kps = detect_dog_keypoints(img)
    print(f"detected keypoints: {len(kps)}")

    # 2) orientation
    okps = compute_keypoint_orientation(img, kps)
    print(f"oriented keypoints: {len(okps)}")

    # 3) descriptors
    desc = compute_sift_descriptor(img, okps)
    print(f"descriptors: {desc}")

    vis = cv.cvtColor((img * 255).astype(np.uint8), cv.COLOR_GRAY2BGR)
    for (x, y, s, th) in okps[:300]:  # draw at most 300
        p = (int(round(x)), int(round(y)))
        q = (int(round(x + 5 * np.cos(th))), int(round(y + 5 * np.sin(th))))
        cv.circle(vis, p, 1, (0, 255, 0), -1)
        cv.line(vis, p, q, (0, 0, 255), 1)
    cv.imwrite("sift_keypoints_vis22.png", vis)
    print("Saved: sift_keypoints_vis.png")

if __name__ == "__main__":
    main()

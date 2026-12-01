"""Homework 2：张正友线性平面标定（不估计畸变、不做非线性优化）。

运行：python calibrate.py
输入：脚本旁的 figs/camera_calib*.jpg
输出：results/intrinsics.txt、results/reprojection_errors.csv
"""

from pathlib import Path
import csv

import cv2
import numpy as np


PATTERN_SIZE = (31, 23)  # 内角点数：(列数, 行数)
CENTRAL_RATIO = 0.7
IMAGE_DIR = Path(__file__).resolve().parent / "figs"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
# 第 21 张棋盘投影很窄；人工选取包含完整棋盘的矩形，仅辅助角点检测。
# 坐标为原图 (x0, y0, x1, y1)，不是手工填写角点，更不参与误差拟合。
DETECTION_ROIS = {"camera_calib21.jpg": (460, 345, 635, 635)}


def detect_corners(image, roi=None):
    """检测完整棋盘；放大/选区只辅助检测，返回值始终是原图坐标。"""
    # 先原图，再统一放大；纵向拉伸用于投影高度被明显压缩的棋盘。
    for sx, sy in [(1, 1), (2, 2), (2, 6)]:
        enlarged = image if (sx, sy) == (1, 1) else cv2.resize(
            image, None, fx=sx, fy=sy, interpolation=cv2.INTER_CUBIC
        )
        found, corners = cv2.findChessboardCornersSB(
            enlarged, PATTERN_SIZE, cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if found:
            corners = corners.reshape(-1, 2).astype(np.float64)
            # resize 按像素中心采样，逆变换需包含半像素偏移。
            return True, (corners + 0.5) / [sx, sy] - 0.5

    if roi is not None:
        x0, y0, x1, y1 = roi
        cropped = image[y0:y1, x0:x1]
        enlarged = cv2.resize(
            cropped, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC
        )
        found, corners = cv2.findChessboardCornersSB(
            enlarged, PATTERN_SIZE, cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if found:
            corners = corners.reshape(-1, 2).astype(np.float64)
            return True, (corners + 0.5) / 4 - 0.5 + [x0, y0]
    return False, None


def normalize_points(points):
    """Hartley 归一化：均值为零，平均到原点的距离为 sqrt(2)。"""
    points = np.asarray(points, dtype=np.float64)
    center = points.mean(axis=0)
    mean_distance = np.linalg.norm(points - center, axis=1).mean()
    if mean_distance <= np.finfo(np.float64).eps:
        raise ValueError("点集没有足够的空间分布，无法归一化。")
    scale = np.sqrt(2.0) / mean_distance
    T = np.array([
        [scale, 0.0, -scale * center[0]],
        [0.0, scale, -scale * center[1]],
        [0.0, 0.0, 1.0],
    ])
    return (points - center) * scale, T


def dlt_homography(world_xy, image_uv):
    """由平面对应点求 H，使 [u,v,1] 与 H[X,Y,1] 成比例。"""
    world_xy = np.asarray(world_xy, dtype=np.float64)
    image_uv = np.asarray(image_uv, dtype=np.float64)
    if len(world_xy) != len(image_uv) or len(world_xy) < 4:
        raise ValueError("估计单应至少需要 4 对对应点。")
    world_n, T_w = normalize_points(world_xy)
    image_n, T_p = normalize_points(image_uv)
    X, Y = world_n.T
    u, v = image_n.T
    A = np.zeros((2 * len(X), 9), dtype=np.float64)
    A[0::2, :3] = np.column_stack((X, Y, np.ones(len(X))))
    A[1::2, 3:6] = A[0::2, :3]
    A[0::2, 6:] = -np.column_stack((u * X, u * Y, u))
    A[1::2, 6:] = -np.column_stack((v * X, v * Y, v))

    # 4 对点时 A 为 8×9，需完整 Vt 才能保留零空间向量；
    # 点数更多时使用薄 SVD，避免生成巨大的 U。
    _, singular_values, Vt = np.linalg.svd(
        A, full_matrices=(A.shape[0] < A.shape[1])
    )
    if singular_values[7] <= singular_values[0] * 1e-12:
        raise ValueError("单应约束退化：请检查点是否共线或重复。")
    H_n = Vt[-1].reshape(3, 3)
    H = np.linalg.solve(T_p, H_n @ T_w)
    # 固定 H[2, 2] = 1，使各视图以相同尺度约定进入内参约束。
    if abs(H[2, 2]) <= np.finfo(np.float64).eps * np.linalg.norm(H):
        raise ValueError("H[2, 2] 接近零，无法按该元素归一化。")
    return H / H[2, 2]


def compute_intrinsics(homographies):
    """利用旋转列正交、等长约束求 B，再闭式恢复完整的 5 参数 K。"""
    if len(homographies) < 3:
        raise ValueError("内参估计至少需要 3 个不同姿态的有效视图。")

    def v_ab(H, a, b):
        # a、b 是列编号；H[:, a] 为该列的三个分量。
        x, y = H[:, a], H[:, b]
        return np.array([
            x[0] * y[0],
            x[0] * y[1] + x[1] * y[0],
            x[1] * y[1],
            x[2] * y[0] + x[0] * y[2],
            x[2] * y[1] + x[1] * y[2],
            x[2] * y[2],
        ])

    rows = []
    for H in homographies:
        rows.append(v_ab(H, 0, 1))
        rows.append(v_ab(H, 0, 0) - v_ab(H, 1, 1))
    V = np.asarray(rows, dtype=np.float64)
    _, singular_values, Vt = np.linalg.svd(V, full_matrices=False)
    if singular_values[-2] <= singular_values[0] * 1e-12:
        raise ValueError("内参约束不足，请增加具有不同倾斜方向的视图。")
    b = Vt[-1]
    if b[0] < 0:
        b = -b
    B11, B12, B22, B13, B23, B33 = b
    B = np.array([
        [B11, B12, B13],
        [B12, B22, B23],
        [B13, B23, B33],
    ])
    if np.linalg.eigvalsh(B)[0] <= 0:
        raise ValueError("估计的 B 不是正定矩阵，无法恢复有效内参。")

    delta = B11 * B22 - B12**2
    oy = (B12 * B13 - B11 * B23) / delta
    ell = B33 - (B13**2 + oy * (B12 * B13 - B11 * B23)) / B11
    fx_squared = ell / B11
    fy_squared = ell * B11 / delta
    if not np.all(np.isfinite([fx_squared, fy_squared])) or min(
        fx_squared, fy_squared
    ) <= 0:
        raise ValueError("内参闭式解的开方项无效。")
    fx, fy = np.sqrt(fx_squared), np.sqrt(fy_squared)
    gamma = -B12 * fx_squared * fy / ell
    ox = gamma * oy / fy - B13 * fx_squared / ell
    return np.array([[fx, gamma, ox], [0.0, fy, oy], [0.0, 0.0, 1.0]])


def extract_extrinsics(H, K):
    """恢复世界（棋盘）到相机的 R、t，并将 R 修正为合法旋转。"""
    A = np.linalg.solve(K, H)
    mu = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    # 单应有整体符号不确定性；棋盘原点应位于相机前方。
    if A[2, 2] < 0:
        mu = -mu
    r1, r2 = mu * A[:, 0], mu * A[:, 1]
    t = mu * A[:, 2]
    R0 = np.column_stack((r1, r2, np.cross(r1, r2)))
    U, _, Vt = np.linalg.svd(R0)
    R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    return R, t


def project(object_points, K, R, t):
    """用实际相机模型投影，而非直接使用各图独立拟合的 H。"""
    object_points = np.asarray(object_points, dtype=np.float64)
    camera_points = object_points @ R.T + t
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError("重投影点不全位于相机前方。")
    homogeneous_pixels = camera_points @ K.T
    return homogeneous_pixels[:, :2] / homogeneous_pixels[:, 2:3]


def reprojection_error(observed, predicted):
    """每点二维欧氏误差的 RMSE，单位为像素。"""
    residual = np.asarray(observed) - np.asarray(predicted)
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def main():
    paths = sorted(
        IMAGE_DIR.glob("camera_calib*.jpg"),
        key=lambda path: int(path.stem.removeprefix("camera_calib")),
    )
    if not paths:
        raise ValueError(f"未找到棋盘格图片：{IMAGE_DIR}")
    cols, rows = PATTERN_SIZE
    object_points = np.zeros((cols * rows, 3), dtype=np.float64)
    object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)

    records, views = [], []
    image_shape = None
    for path in paths:
        record = {
            "image": path.name, "status": "ok",
            "detected_corners": 0, "used_corners": 0, "rmse_px": "N/A",
        }
        records.append(record)
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            record["status"] = "read_failed"
            continue
        if image_shape is None:
            image_shape = image.shape
        elif image.shape != image_shape:
            raise ValueError("各图尺寸不同，不能直接共享同一套像素内参。")
        found, corners = detect_corners(image, DETECTION_ROIS.get(path.name))
        if not found:
            record["status"] = "detection_failed"
            continue
        record["detected_corners"] = len(corners)
        height, width = image.shape
        mask = (
            (np.abs(corners[:, 0] - width / 2) <= CENTRAL_RATIO * width / 2)
            & (np.abs(corners[:, 1] - height / 2) <= CENTRAL_RATIO * height / 2)
        )
        record["used_corners"] = int(mask.sum())
        # 可视化与坐标保存使用原图坐标，不改变后续标定计算。
        corner_dir = OUTPUT_DIR / "corners"
        corner_dir.mkdir(parents=True, exist_ok=True)
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for (u, v), used in zip(corners, mask):
            color = (0, 200, 0) if used else (0, 140, 255)
            cv2.circle(canvas, (int(round(u)), int(round(v))), 2, color, 1)
        cv2.imwrite(str(corner_dir / f"{path.stem}_corners.png"), canvas)
        np.savetxt(
            corner_dir / f"{path.stem}_corners.csv",
            np.column_stack((object_points[:, :2], corners, mask.astype(int))),
            delimiter=",", header="X,Y,u,v,used_for_calibration", comments="",
            fmt=["%d", "%d", "%.8f", "%.8f", "%d"],
        )
        try:
            H = dlt_homography(object_points[mask, :2], corners[mask])
        except ValueError as error:
            record["status"] = "homography_failed"
            print(f"{path.name}: {error}")
            continue
        views.append((record, corners, H))

    K = compute_intrinsics([H for _, _, H in views])
    total_squared_error, total_points = 0.0, 0
    for record, corners, H in views:
        R, t = extract_extrinsics(H, K)
        predicted = project(object_points, K, R, t)
        record["rmse_px"] = reprojection_error(corners, predicted)
        total_squared_error += float(np.sum((corners - predicted)**2))
        total_points += len(corners)
    overall_rmse = np.sqrt(total_squared_error / total_points)

    summary = (
        "Linear planar camera calibration (no distortion / no refinement)\n"
        f"Images used: {len(views)} / {len(paths)}\n"
        f"Image size (width, height): {image_shape[1]}, {image_shape[0]}\n"
        f"Inner corners (cols, rows): {cols}, {rows}\n"
        f"Central width/height ratio for calibration: {CENTRAL_RATIO}\n"
        "Evaluation: all detected corners in each calibrated image\n"
        "Pixel coordinates: original images, including white borders\n\n"
        "Detection: original / 2x / anisotropic resize; image 21 has a manual ROI.\n"
        "All detected coordinates are mapped back to the original image.\n\n"
        f"K =\n{np.array2string(K, precision=8, suppress_small=True)}\n\n"
        f"fx = {K[0, 0]:.8f} px\n"
        f"fy = {K[1, 1]:.8f} px\n"
        f"ox = {K[0, 2]:.8f} px\n"
        f"oy = {K[1, 2]:.8f} px\n"
        f"gamma = {K[0, 1]:.8f} px\n"
        f"Overall reprojection RMSE = {overall_rmse:.8f} px\n"
        f"Total evaluated points = {total_points}\n"
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "intrinsics.txt").write_text(summary, encoding="utf-8")
    with (OUTPUT_DIR / "reprojection_errors.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        for record in records:
            row = record.copy()
            if row["status"] == "ok":
                row["rmse_px"] = f"{row['rmse_px']:.8f}"
            writer.writerow(row)

    print(summary)
    print(f"{'image':<23} {'status':<20} {'detected':>8} {'used':>6} {'RMSE (px)':>12}")
    for record in records:
        error = record["rmse_px"]
        error_text = f"{error:.6f}" if isinstance(error, float) else error
        print(
            f"{record['image']:<23} {record['status']:<20} "
            f"{record['detected_corners']:>8} {record['used_corners']:>6} "
            f"{error_text:>12}"
        )
    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

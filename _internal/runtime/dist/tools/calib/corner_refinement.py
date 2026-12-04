"""Native-image second-pass refinement shared by calibration and experiments."""
import cv2
import numpy as np

ALGORITHM = 'native-subpix-then-quality-subpix-v1'

LIMITS = dict(border_px=8, patch_contrast_min=25., patch_std_min=10.,
              gradient_eigen_ratio_min=.03, subpixel_shift_max_px=1.5,
              min_corners_per_view=32)


def inspect(gray, points, sparse_eigen=False, subpixel_shift_max_px=LIMITS['subpixel_shift_max_px']):
    """Assess every point on native pixels, independent of fitted residuals."""
    points = np.asarray(points, np.float32).reshape(-1, 2)
    refined = points.copy()
    valid = np.isfinite(points).all(axis=1)
    h, w = gray.shape
    inside = valid & (points[:, 0] >= 8) & (points[:, 0] < w-8) & (points[:, 1] >= 8) & (points[:, 1] < h-8)
    if inside.any():
        refined[inside] = cv2.cornerSubPix(gray, points[inside].reshape(-1, 1, 2).copy(),
            (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .001)).reshape(-1, 2)
    eigen = None if sparse_eigen else cv2.cornerEigenValsAndVecs(gray, 5, 3)
    records, keep = [], []
    for i, p in enumerate(points):
        reasons = []
        record = {'index': i, 'original_uv': p.tolist(), 'refined_uv': refined[i].tolist()}
        if not inside[i]:
            reasons.append('border_or_nonfinite')
        else:
            x, y = np.rint(p).astype(int)
            patch = gray[y-5:y+6, x-5:x+6].astype(float)
            contrast = float(np.percentile(patch, 90)-np.percentile(patch, 10))
            std = float(patch.std())
            eig = (cv2.cornerEigenValsAndVecs(gray[y-5:y+6, x-5:x+6], 5, 3)[5, 5, :2]
                   if sparse_eigen else eigen[y, x, :2])
            ratio = float(min(eig) / max(float(max(eig)), 1e-12))
            shift = float(np.linalg.norm(refined[i]-p))
            record.update(contrast=contrast, patch_std=std, eigen_ratio=ratio, subpixel_shift_px=shift)
            if contrast < LIMITS['patch_contrast_min']: reasons.append('low_contrast')
            if std < LIMITS['patch_std_min']: reasons.append('low_texture')
            if ratio < LIMITS['gradient_eigen_ratio_min']: reasons.append('edge_not_corner')
            if not np.isfinite(shift):
                reasons.append('unstable_refinement')
            elif subpixel_shift_max_px is not None and shift > subpixel_shift_max_px:
                reasons.append('unstable_refinement')
        record.update(accepted=not reasons, reasons=reasons)
        records.append(record)
        keep.append(not reasons)
    return refined.astype(np.float64), np.asarray(keep), records


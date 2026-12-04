"""Statistics of original-image 2D corner reprojection residuals."""
import numpy as np

def summarize(errors):
    chunks=[np.asarray(e,dtype=float).reshape(-1,2) for e in errors if np.asarray(e).size]
    if not chunks: return None
    uv=np.concatenate(chunks)
    if not np.isfinite(uv).all():raise ValueError('non-finite reprojection residual')
    distances=np.linalg.norm(uv,axis=1)
    return {'definition':'Euclidean corner distance in original image pixels; std uses ddof=0',
            'corner_count':len(distances),'view_count':len(chunks),
            'coordinate_rms_px':float(np.sqrt(np.mean(uv**2))),
            'distance_rms_px':float(np.sqrt(np.mean(distances**2))),
            'mean_px':float(np.mean(distances)),'median_px':float(np.median(distances)),
            'std_px':float(np.std(distances,ddof=0)),'p95_px':float(np.percentile(distances,95)),
            'max_px':float(np.max(distances))}

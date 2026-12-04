"""Parameterized version of the 20261116 two-session KB4 stereo method.

The fitting equations, time-block holdout and fixed-intrinsic stereo objective
follow Downloads/stereo_calibration_code_20261116/src/{calibrate,stereo}.py.
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def detector(border: int, family: str):
    from common import board_config
    params = cv2.aruco.DetectorParameters()
    params.markerBorderBits = border
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 40
    params.relativeCornerRefinmentWinSize = 1.6
    params.cornerRefinementMaxIterations = 100
    params.cornerRefinementMinAccuracy = .001
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, board_config.FAMILIES[family])), params)


def native_tags(gray, det, board):
    corners, ids, _ = det.detectMarkers(gray)
    result = {}
    if ids is not None:
        h, w = gray.shape
        for pts, tag in zip(corners, ids.ravel()):
            p = pts.reshape(4, 2)
            if 0 <= tag < board["rows"] * board["cols"] and p[:, 0].min() > 7 and p[:, 0].max() < w-8 \
                    and p[:, 1].min() > 7 and p[:, 1].max() < h-8:
                result[int(tag)] = p.astype(float)
    return result


def object_for(tag, board):
    size, step = board["tag_size"], board["tag_size"] * (1 + board["tag_spacing"])
    column = tag % board["cols"]
    if board.get("flip_x", False):
        column = board["cols"] - 1 - column
    x, y = column * step, (tag // board["cols"]) * step
    # cv2.aruco returns marker corners in TL, TR, BR, BL order.
    return np.array([[x, y, 0], [x+size, y, 0], [x+size, y+size, 0], [x, y+size, 0]], float)


def enrich(record, board, image_size):
    tags = record["tags"]
    if len(tags) < 8:
        return None
    ids = sorted(tags)
    obj = np.concatenate([object_for(i, board) for i in ids])
    img = np.concatenate([tags[i] for i in ids]).astype(float)
    if cv2.contourArea(cv2.convexHull(img.astype("float32"))) <= image_size[0] * image_size[1] * .012:
        return None
    return dict(record, obj=obj, img=img)


def split(records, maximum):
    test = [r for r in records if 8 <= r["time"] % 20 < 12]
    train = [r for r in records if not 7.2 <= r["time"] % 20 < 12.8]
    if len(train) > maximum:
        train = [train[i] for i in np.linspace(0, len(train)-1,maximum).round().astype(int)]
    return train, test


def project(obj, rv, tv, K, D):
    return cv2.fisheye.projectPoints(obj.reshape(1,-1,3), np.asarray(rv).reshape(3,1),
                                     np.asarray(tv).reshape(3,1), K, D.reshape(4,1))[0].reshape(-1,2)


def pose(obj, img, K, D):
    normalized = cv2.fisheye.undistortPoints(img.reshape(1,-1,2), K, D.reshape(4,1)).reshape(-1,2)
    ok, rv, tv = cv2.solvePnP(obj, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("board pose solve failed")
    fitted = least_squares(lambda x:(project(obj,x[:3],x[3:],K,D)-img).ravel(),
                           np.r_[rv.ravel(),tv.ravel()], max_nfev=35, ftol=1e-9,xtol=1e-9,gtol=1e-8)
    return fitted.x[:3], fitted.x[3:], project(obj,fitted.x[:3],fitted.x[3:],K,D)-img


def stats(values):
    v = np.asarray(values,float)
    if not len(v):
        return None
    return dict(n=len(v),rms=float(np.sqrt(np.mean(v*v))),mean=float(v.mean()),
                median=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(v.max()))


def _initial_pose(obj, img, K, D):
    normalized = cv2.fisheye.undistortPoints(
        np.asarray(img, float).reshape(1, -1, 2), K, D.reshape(4, 1)
    ).reshape(-1, 2)
    ok, rv, tv = cv2.solvePnP(
        np.asarray(obj, float), normalized, np.eye(3), None,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or not np.isfinite(rv).all() or not np.isfinite(tv).all():
        raise ValueError("board pose solve failed while initializing sparse KB4 fit")
    return rv.ravel(), tv.ravel()


def _fit_mono_sparse(records, size, prior, max_rms):
    """Full-view KB4 bundle adjustment with a block-sparse Jacobian.

    OpenCV's fisheye calibrator forms a dense system containing every view
    pose. Its cost becomes prohibitive beyond a few hundred views. Here every
    observation still participates, but each residual is marked as depending
    only on the eight shared intrinsics and its own six-parameter board pose.
    """
    K0 = np.asarray(prior["K"], float).reshape(3, 3)
    D0 = np.asarray(prior["D"], float).reshape(4)
    poses = [_initial_pose(row["obj"], row["img"], K0, D0) for row in records]
    x0 = np.r_[
        K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2], D0,
        np.concatenate([np.r_[rv, tv] for rv, tv in poses]),
    ]

    point_counts = np.asarray([len(row["img"]) for row in records], int)
    residual_offsets = np.r_[0, np.cumsum(point_counts * 2)]
    n_residuals = int(residual_offsets[-1])
    n_parameters = 8 + 6 * len(records)
    sparsity = lil_matrix((n_residuals, n_parameters), dtype=np.int8)
    for index, (start, stop) in enumerate(zip(residual_offsets[:-1], residual_offsets[1:])):
        sparsity[start:stop, :8] = 1
        sparsity[start:stop, 8 + 6 * index:14 + 6 * index] = 1

    def unpack_intrinsics(x):
        K = np.array([[x[0], 0.0, x[2]], [0.0, x[1], x[3]], [0.0, 0.0, 1.0]])
        return K, x[4:8]

    def objective(x):
        K, D = unpack_intrinsics(x)
        output = np.empty(n_residuals, float)
        for index, (row, start, stop) in enumerate(
            zip(records, residual_offsets[:-1], residual_offsets[1:])
        ):
            offset = 8 + 6 * index
            predicted = project(row["obj"], x[offset:offset + 3],
                                x[offset + 3:offset + 6], K, D)
            output[start:stop] = (predicted - row["img"]).ravel()
        if not np.isfinite(output).all():
            output[~np.isfinite(output)] = 1e6
        return output

    width, height = size
    lower = np.full(n_parameters, -np.inf)
    upper = np.full(n_parameters, np.inf)
    lower[:8] = [0.05 * width, 0.05 * width, -0.25 * width, -0.25 * height,
                 -10.0, -10.0, -10.0, -10.0]
    upper[:8] = [3.0 * width, 3.0 * width, 1.25 * width, 1.25 * height,
                 10.0, 10.0, 10.0, 10.0]
    fitted = least_squares(
        objective, x0, bounds=(lower, upper), jac_sparsity=sparsity.tocsr(),
        x_scale="jac", method="trf", loss="linear", max_nfev=80,
        ftol=1e-9, xtol=1e-9, gtol=1e-8,
    )
    K, D = unpack_intrinsics(fitted.x)
    residual = objective(fitted.x)
    errors = [
        np.linalg.norm(residual[start:stop].reshape(-1, 2), axis=1)
        for start, stop in zip(residual_offsets[:-1], residual_offsets[1:])
    ]
    rms = float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))
    if not fitted.success and not np.isfinite(rms):
        raise ValueError(f"sparse KB4 fit failed: {fitted.message}")
    if max_rms is not None and rms > max_rms:
        raise ValueError(f"KB4 fit RMS {rms:.2f} px is unusable; check board and corner observations")
    return dict(K=K, D=D.reshape(4, 1), rms=rms, records=records, errors=errors,
                solver="scipy sparse full-view bundle adjustment",
                optimizer_status=int(fitted.status), optimizer_message=str(fitted.message),
                optimizer_evaluations=int(fitted.nfev))


def fit_mono(records, size, prior=None, max_rms=5.0):
    if len(records) < 20:
        raise ValueError(f"only {len(records)} usable camera views; need 20")
    if len(records) >= 300:
        if prior is None:
            # OpenCV is retained only as an initializer. The returned model
            # below is always refined against every original view.
            indices = np.linspace(0, len(records) - 1, 160).round().astype(int)
            seed = fit_mono([records[index] for index in indices], size, max_rms=None)
            prior = seed
        return _fit_mono_sparse(records, size, prior, max_rms)
    w,h = size
    obj = [r["obj"].reshape(1,-1,3).astype("float64") for r in records]
    img = [r["img"].reshape(1,-1,2).astype("float64") for r in records]
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    seeds=[]
    if prior is not None:
        seeds.append((np.asarray(prior["K"],float),np.asarray(prior["D"],float).reshape(4,1)))
    for fraction in ((.28,.42,.46,.55) if w==h else (.46,.42,.55,.35)):
        seeds.append((np.array([[w*fraction,0,(w-1)/2],[0,w*fraction,(h-1)/2],[0,0,1.]],float),np.zeros((4,1))))
    best=None
    failures=[]
    for K0,D0 in seeds:
        try:
            rms,K,D,rv,tv=cv2.fisheye.calibrate(obj,img,size,K0.copy(),D0.copy(),flags=flags,
                criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,1e-9))
        except cv2.error as exc:
            failures.append(str(exc).splitlines()[0])
            continue
        if not np.isfinite(rms) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or not np.isfinite(D).all():
            continue
        if best is None or rms<best[0]:
            best=(float(rms),K,D,rv,tv)
        if rms<1:
            break
    if best is None:
        raise ValueError("all KB4 starts failed: "+("; ".join(dict.fromkeys(failures)) or "nonphysical fit"))
    rms,K,D,rv,tv=best
    if max_rms is not None and rms>max_rms:
        raise ValueError(f"KB4 fit RMS {rms:.2f} px is unusable; check board and corner observations")
    if not np.isfinite(K).all() or min(K[0,0],K[1,1]) <= 0 or not np.isfinite(D).all():
        raise ValueError("nonphysical camera fit")
    errors=[np.linalg.norm(project(r["obj"],a,b,K,D)-r["img"],axis=1) for r,a,b in zip(records,rv,tv)]
    return dict(K=K,D=D.reshape(4,1),rms=float(rms),records=records,errors=errors,
                solver="opencv dense fisheye calibration")


def robust_mono(records, size, prior=None, strict=False):
    current=list(records)
    removed=[]
    maximum_iterations=10 if strict else 1
    for _ in range(maximum_iterations):
        fit=fit_mono(current,size,prior)
        view_rms=np.array([np.sqrt(np.mean(e*e)) for e in fit["errors"]])
        med=np.median(view_rms)
        sigma=1.4826*np.median(abs(view_rms-med))
        limit=max(.75,med+3*sigma) if strict else max(2.,med+4*sigma)
        good=view_rms<=limit
        if np.all(good):
            fit["view_rms_px"]=view_rms
            fit["outlier_limit_px"]=float(limit)
            return fit,removed
        removed.extend({"frame":r["frame"],"rms_px":float(e),"limit_px":float(limit)}
                       for r,e,keep in zip(current,view_rms,good) if not keep)
        current=[r for r,keep in zip(current,good) if keep]
    raise ValueError("mono frame rejection did not converge after 10 iterations")


def validate_mono(records, fit):
    errors=[]
    for r in records:
        try:
            _,_,delta=pose(r["obj"],r["img"],fit["K"],fit["D"])
            errors.extend(np.linalg.norm(delta,axis=1))
        except (ValueError,cv2.error):
            continue
    return stats(errors)


def stereo_residual(params,record,pose_vec,f0,f1):
    R=cv2.Rodrigues(params[:3])[0];R0=cv2.Rodrigues(pose_vec[:3])[0]
    rv1=cv2.Rodrigues(R@R0)[0].ravel();tv1=R@pose_vec[3:]+params[3:6]
    a=project(record["obj"],pose_vec[:3],pose_vec[3:],f0["K"],f0["D"])
    b=project(record["obj"],rv1,tv1,f1["K"],f1["D"])
    return a,b


def fit_stereo(records, f0, f1):
    if len(records)<12:
        raise ValueError(f"only {len(records)} synchronized board pairs; need 12")
    poses=[];rot=[];trans=[]
    for rec in records:
        a,b,_=pose(rec["obj"],rec["img0"],f0["K"],f0["D"])
        c,d,_=pose(rec["obj"],rec["img1"],f1["K"],f1["D"])
        R=cv2.Rodrigues(c)[0]@cv2.Rodrigues(a)[0].T
        rot.append(R);trans.append(d-R@b);poses.append(np.r_[a,b])
    R=Rotation.from_matrix(np.asarray(rot)).mean().as_matrix()
    x0=np.r_[cv2.Rodrigues(R)[0].ravel(),np.median(trans,axis=0),np.concatenate(poses)]
    lengths=[4*len(r["obj"]) for r in records];offsets=np.r_[0,np.cumsum(lengths)]
    sparsity=lil_matrix((sum(lengths),len(x0)),dtype=int)
    for i,r in enumerate(records):
        start,end=offsets[i:i+2]
        sparsity[start:end,6+i*6:12+i*6]=1
        sparsity[start+len(r["obj"])*2:end,:6]=1
    def objective(x):
        pieces=[]
        for i,r in enumerate(records):
            a,b=stereo_residual(x[:6],r,x[6+i*6:12+i*6],f0,f1)
            pieces.extend(((a-r["img0"]).ravel(),(b-r["img1"]).ravel()))
        return np.concatenate(pieces)
    fit=least_squares(objective,x0,jac_sparsity=sparsity.tocsr(),x_scale="jac",loss="soft_l1",
                      f_scale=1.,max_nfev=120,ftol=1e-9,xtol=1e-10,gtol=1e-7)
    residual=objective(fit.x)
    view_rms=np.array([np.sqrt(np.mean(residual[offsets[i]:offsets[i+1]]**2)*2) for i in range(len(records))])
    return fit.x[:6],view_rms,dict(optimizer_success=bool(fit.success),message=fit.message,
                                    rms_pixel_distance_both_cameras=float(np.sqrt(np.mean(residual**2)*2)))


def cross_validate(records,params,f0,f1):
    R=cv2.Rodrigues(params[:3])[0];t=params[3:6]
    forward=[];backward=[]
    for rec in records:
        obj=rec["obj"]
        try:
            rv0,tv0,_=pose(obj,rec["img0"],f0["K"],f0["D"])
            rv1,tv1,_=pose(obj,rec["img1"],f1["K"],f1["D"])
        except (ValueError,cv2.error):
            continue
        r0=cv2.Rodrigues(rv0)[0];r1=cv2.Rodrigues(rv1)[0]
        forward.extend(np.linalg.norm(project(obj,cv2.Rodrigues(R@r0)[0].ravel(),R@tv0+t,f1["K"],f1["D"])-rec["img1"],axis=1))
        backward.extend(np.linalg.norm(project(obj,cv2.Rodrigues(R.T@r1)[0].ravel(),R.T@(tv1-t),f0["K"],f0["D"])-rec["img0"],axis=1))
    return {"cam0_pose_to_cam1_px":stats(forward),"cam1_pose_to_cam0_px":stats(backward)}

"""Joint stereo calibration with Schur elimination of per-view board poses.

Both camera models are optimized on real target corners. No factory baseline or
factory parameter penalty enters the objective. NumPy avoids the broken SciPy
LAPACK DLL on the packaged Windows runtime.
"""
import numpy as np


def optimize(global0, poses0, residual, max_iter=30, huber=2., active=None, progress=None, feasible=None):
    g, poses = np.array(global0, float), np.array(poses0, float)
    active = np.arange(len(g)) if active is None else np.asarray(active, int)
    lam, history = 1e-3, []

    def cost(gg, pp):
        if feasible is not None and not feasible(gg):return float('inf')
        rs = [residual(gg, pose, i) for i, pose in enumerate(pp)]
        if any(not np.isfinite(r).all() for r in rs):
            return float('inf')
        return sum(float(np.sum(np.where(np.abs(r) <= huber, r*r,
                                        2*huber*np.abs(r)-huber*huber))) for r in rs)

    current = cost(g, poses)
    for iteration in range(max_iter):
        H, b = np.zeros((len(active), len(active))), np.zeros(len(active))
        blocks = []
        for i, pose in enumerate(poses):
            r = residual(g, pose, i)
            weight = np.sqrt(np.minimum(1., huber / np.maximum(np.abs(r), 1e-12)))
            Jg, Jp = np.empty((len(r), len(active))), np.empty((len(r), 6))
            for column, j in enumerate(active):
                step = 1e-6 * max(1., abs(g[j]))
                trial = g.copy(); trial[j] += step
                Jg[:, column] = (residual(trial, pose, i) - r) / step
            for j in range(6):
                trial = pose.copy(); trial[j] += 1e-6
                Jp[:, j] = (residual(g, trial, i) - r) / 1e-6
            Jg *= weight[:, None]; Jp *= weight[:, None]; r = r * weight
            Hp = Jp.T @ Jp
            bp, cross = Jp.T @ r, Jg.T @ Jp
            H += Jg.T @ Jg; b += Jg.T @ r
            Hp += np.diag(lam * (np.diag(Hp) + 1e-9))
            blocks.append((Hp, bp, cross))
        S, rhs = H + np.diag(lam * (np.diag(H) + 1e-9)), -b
        for Hp, bp, cross in blocks:
            solved = np.linalg.solve(Hp, np.column_stack([bp, cross.T]))
            S -= cross @ solved[:, 1:]
            rhs += cross @ solved[:, 0]
        try:
            dg = np.linalg.solve(S, rhs)
            dp = np.array([-np.linalg.solve(Hp, bp + cross.T @ dg) for Hp, bp, cross in blocks])
        except np.linalg.LinAlgError:
            lam *= 10
            continue
        trial = g.copy(); trial[active] += dg
        proposed = cost(trial, poses + dp)
        accepted = proposed < current
        if accepted:
            improvement = current - proposed
            g, poses, current = trial, poses + dp, proposed
            lam = max(lam / 3., 1e-9)
        else:
            improvement = 0.
            lam *= 5.
        history.append(dict(iteration=iteration+1, cost=current, accepted=accepted, damping=lam))
        if progress:
            progress(iteration+1, current, accepted)
        if accepted and (np.linalg.norm(dg) < 1e-7 or improvement < 1e-7 * max(1., current)):
            break
    return g, poses, history


def refine(cams, fits, ext, order, ref, board_args, api, max_views=100, pose_cams=None):
    if len(order) != 2:
        return {'status': 'not_applicable', 'reason': 'joint refinement currently uses one stereo pair'}
    left, right = order
    if left != ref or fits[left]['flip_x'] != fits[right]['flip_x']:
        return {'status': 'not_applicable', 'reason': 'inconsistent board coordinate layout'}
    board = api.AprilGrid(*board_args, flip_x=fits[left]['flip_x'])
    models = [fits[n]['model'] for n in order]
    nd = [len(fits[n]['D']) for n in order]
    offsets = [6, 10 + nd[0]]
    initial = ext[right]
    g0 = np.concatenate([
        np.r_[api.so3_log(initial['R']), initial['t']],
        *[
            np.r_[fits[n]['K'][0, 0], fits[n]['K'][1, 1], fits[n]['K'][0, 2],
                  fits[n]['K'][1, 2], fits[n]['D']]
            for n in order
        ],
    ])

    def camera(g, index):
        start = offsets[index]
        fx, fy, cx, cy = g[start:start+4]
        return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]]), g[start+4:start+4+nd[index]]

    def feasible(g):
        if not np.isfinite(g).all():return False
        for cam in range(2):
            k,d=camera(g,cam)
            if min(k[0,0],k[1,1])<=1:return False
            if models[cam]=='pinhole-equi' and not api.equi_monotonic(d):return False
        return True

    def observations(c, index):
        ids = c['ids'][index]
        return np.concatenate([board.points[i] for i in ids]), np.asarray(c['imgs'][index]).reshape(-1, 2)

    a, b = cams[left], cams[right]
    ta, tb = np.asarray(a['times']), np.asarray(b['times'])
    # Pair using the original video clock, not the sparse intrinsic view spacing.
    dt = min(np.median(np.diff(ta)), np.median(np.diff(tb)))
    tolerance = min(.0005, .45 * dt)
    pairs, used = [], set()
    paired_times = [set(),set()]
    for i, t in enumerate(ta):
        j = int(np.argmin(abs(tb-t)))
        if j in used or abs(tb[j]-t) > tolerance:
            continue
        obs = [observations(a, i), observations(b, j)]
        k, d = camera(g0, 0)
        pose = api._pnp_pose(models[0], k, d, obs[0][0].reshape(-1, 1, 3), obs[0][1].reshape(-1, 1, 2))
        if pose is None:
            continue
        pairs.append((obs, np.r_[api.so3_log(pose[0]), pose[1]], float(abs(tb[j]-t))))
        used.add(j)
        paired_times[0].add(float(t));paired_times[1].add(float(tb[j]))
    if len(pairs) < 14:
        return {'status': 'insufficient_pairs', 'pairs': len(pairs)}
    held = [p for i, p in enumerate(pairs) if i % 5 == 0]
    training = [p for i, p in enumerate(pairs) if i % 5]
    training = [training[i] for i in np.linspace(0, len(training)-1, min(max_views, len(training))).astype(int)]
    stereo_training_count = len(training)
    # Keep selected single-eye observations in the final joint objective.
    # Views in a held-out stereo pair are excluded from both mono branches.
    mono_counts = [0,0]
    for cam,name in enumerate(order):
        c=(pose_cams or cams)[name]
        for i,stamp in enumerate(c['times']):
            if float(stamp) in paired_times[cam]:continue
            obj,img=observations(c,i)
            k,d=camera(g0,cam)
            pose=api._pnp_pose(models[cam],k,d,obj.reshape(-1,1,3),img.reshape(-1,1,2))
            if pose is None:continue
            Rb,tb_pose=pose
            if cam:
                Rb=initial['R'].T @ Rb
                tb_pose=initial['R'].T @ (tb_pose-initial['t'])
            obs=[(np.empty((0,3)),np.empty((0,2))) for _ in range(2)]
            obs[cam]=(obj,img)
            training.append((obs,np.r_[api.so3_log(Rb),tb_pose],0.))
            mono_counts[cam]+=1

    def residual_for(data):
        def residual(g, pose, index):
            R, t = api.so3_exp(g[:3]), g[3:6]
            Rp, tp = api.so3_exp(pose[:3]), pose[3:6]
            errors = []
            for cam, (obj, img) in enumerate(data[index][0]):
                k, d = camera(g, cam)
                if not np.isfinite(g).all() or min(k[0, 0], k[1, 1]) <= 1:
                    return np.full(sum(p.size for _, p in data[index][0]), 1e6)
                pts = obj @ Rp.T + tp
                if cam:
                    pts = pts @ R.T + t
                errors.append((api._project_cam(models[cam], pts, k, d) - img).ravel())
            return np.concatenate(errors)
        return residual

    residual = residual_for(training)
    poses = np.array([p[1] for p in training])
    log = lambda it, cost, accepted: print(f'  [stereo] iter {it}: cost={cost:.3f}, accepted={accepted}', flush=True)
    g1, poses1, first = optimize(g0, poses, residual, max_iter=12, active=np.arange(6), progress=log, feasible=feasible)
    g, poses, history = optimize(g1, poses1, residual, max_iter=60, progress=log, feasible=feasible)

    def validation(gg):
        rs = []
        res = residual_for(held)
        for i, (_, pose, _) in enumerate(held):
            x, r = api._lm_solve(lambda p: res(gg, p, i), pose, max_iter=12)
            rs.append(r)
        return float(np.sqrt(np.mean(np.concatenate(rs)**2)))

    before, after = validation(g0), validation(g)
    physical = bool(np.isfinite(g).all())
    for cam in range(2):
        k, d = camera(g, cam)
        physical = physical and min(k[0, 0], k[1, 1]) > 1
        if models[cam] == 'pinhole-equi':
            theta = np.linspace(0, 1.8, 300)
            derivative = 1 + sum((2*j+3)*d[j]*theta**(2*j+2) for j in range(4))
            physical = physical and bool(np.all(derivative > 0))
    accepted = physical and np.isfinite(after) and after <= before * 1.02
    if not accepted:
        return {'status': 'rejected', 'validation_before_px': before, 'validation_after_px': after}
    R, t = api.so3_exp(g[:3]), g[3:6]
    T = np.eye(4); T[:3, :3], T[:3, 3] = R, t
    initial_baseline = float(np.linalg.norm(initial['t']) * 1000)
    for cam, name in enumerate(order):
        k, d = camera(g, cam)
        fits[name].update(K=k, D=d, intr_source='local joint stereo bundle adjustment')
        poses_all, times, errors = [], [], []
        pose_cam = (pose_cams or cams)[name]
        for i, stamp in enumerate(pose_cam['times']):
            obj, img = observations(pose_cam, i)
            p = api._pnp_pose(models[cam], k, d, obj.reshape(-1, 1, 3), img.reshape(-1, 1, 2))
            if p is None:
                continue
            obj, img = np.asarray(obj), np.asarray(img)
            def pose_residual(x):
                return (api._project_cam(models[cam], obj @ api.so3_exp(x[:3]).T + x[3:6], k, d)-img).ravel()
            x, error = api._lm_solve(pose_residual, np.r_[api.so3_log(p[0]), p[1]], max_iter=20)
            p = api.so3_exp(x[:3]), x[3:6]
            poses_all.append(p); times.append(stamp)
            errors.append((api._project_cam(models[cam], obj @ p[0].T + p[1], k, d)-img).ravel())
        from reprojection_metrics import summarize
        fits[name].update(reprojection_stats=summarize(errors), poses=poses_all, pose_times=times, per_view=[float(np.sqrt(np.mean(r*r))) for r in errors],
                          rms=float(np.sqrt(np.mean(np.concatenate(errors)**2))))
    ext[right] = dict(R=R, t=t, n_pairs=len(pairs), observable=True,
                      source='joint stereo bundle adjustment', path=[left, right])
    return dict(status='accepted', training_pairs=stereo_training_count, mono_only_training_views=mono_counts, validation_pairs=len(held),
                max_pair_dt_ms=max(p[2] for p in pairs)*1000, baseline_before_mm=initial_baseline,
                baseline_fixed_intrinsics_mm=float(np.linalg.norm(g1[3:6])*1000),
                baseline_mm=float(np.linalg.norm(t)*1000), validation_before_px=before,
                validation_after_px=after, coordinate_rms_px=float(np.sqrt(np.mean(np.concatenate(
                    [residual(g, p, i) for i, p in enumerate(poses)])**2))),
                factory_prior_in_objective=False, history=first+history)

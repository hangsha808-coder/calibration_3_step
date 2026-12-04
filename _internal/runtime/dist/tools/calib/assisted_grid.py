"""Fixed-factory tangent-view tag recovery; every measurement stays on native pixels."""
import cv2
import numpy as np
from corner_refinement import inspect

ALGORITHM = 'native-refined-plus-fixed-factory-assisted-refined-no-shift-limit-v2'


class AssistedGrid:
    def __init__(self, prior, size, api, max_subpixel_shift_px=None, max_gradient_shift_px=None):
        if not prior or prior['model'] != 'pinhole-equi':
            raise ValueError('inverse-projection recovery requires this camera own equidistant factory prior')
        self.api, self.prior, self.maps = api, prior, []
        self.max_subpixel_shift_px = max_subpixel_shift_px
        self.max_gradient_shift_px = max_gradient_shift_px
        self.prior = dict(prior, K=np.asarray(prior['K'],float), D=np.asarray(prior['D'],float))
        self.counts = {
            'frames': 0,
            'native_tags': 0,
            'assisted_tags': 0,
            'candidate_tags': 0,
            'initial_quality_rejected': 0,
            'short_edge_rejected': 0,
            'final_quality_rejected': 0,
        }
        yy, xx = np.mgrid[:640, :640]
        rays = np.stack(((xx-319.5)/340, (yy-319.5)/340, np.ones_like(xx)), axis=-1)
        for yaw, pitch in [(0, 0), (-60, 0), (60, 0), (0, -60), (0, 60)]:
            y, p = np.radians([yaw, pitch])
            R = np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]]) @ np.array([[1,0,0],[0,np.cos(p),-np.sin(p)],[0,np.sin(p),np.cos(p)]])
            ray = rays @ R.T
            uv = self.project(ray.reshape(-1, 3)).reshape(640, 640, 2)
            uv[np.arctan2(np.linalg.norm(ray[..., :2], axis=-1),ray[..., 2]) > 1.8] = -100
            self.maps.append((R, uv[...,0].astype('float32'), uv[...,1].astype('float32')))

    def project(self, rays):
        p = self.prior
        return self.api._project_cam(p['model'], rays, p['K'], p['D'])

    def detect(self, gray, board, detector):
        _, native, ids = self.api._detect_once(gray, board, detector)
        tags = {tag: points for tag, points in zip(ids, native.reshape(-1,4,2))}
        native_ids = set(tags)
        for R, mx, my in self.maps:
            tile = cv2.remap(gray,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=127)
            for scale in (1, 2):
                im = tile if scale == 1 else cv2.resize(tile,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
                _, uv, found = self.api._detect_once(im,board,detector)
                for tag, pts in zip(found,uv.reshape(-1,4,2)):
                    if tag in tags: continue
                    pts = (pts+.5)/scale-.5
                    rays = np.column_stack(((pts-[319.5,319.5])/340,np.ones(4))) @ R.T
                    if (np.arctan2(np.linalg.norm(rays[:,:2],axis=1),rays[:,2]) > 1.8).any(): continue
                    tags[tag] = self.project(rays)
        gradients = (cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)/8,cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)/8)
        accepted, points = [], []
        self.counts['candidate_tags'] += len(tags)
        for tag, pts in sorted(tags.items()):
            sub, keep, _ = inspect(
                gray, pts, sparse_eigen=True, subpixel_shift_max_px=self.max_subpixel_shift_px
            )
            if not keep.all():
                self.counts['initial_quality_rejected'] += 1
                continue
            if np.min(np.linalg.norm(sub-np.roll(sub,-1,axis=0),axis=1)) < 12:
                self.counts['short_edge_rejected'] += 1
                continue
            grad, _ = gradient_corner(
                gray, sub, gradients, max_shift_px=self.max_gradient_shift_px
            )
            _, valid, _ = inspect(
                gray, grad, sparse_eigen=True, subpixel_shift_max_px=self.max_subpixel_shift_px
            )
            if not valid.all():
                self.counts['final_quality_rejected'] += 1
                continue
            accepted.append(tag); points.append(grad)
        self.counts['frames'] += 1
        self.counts['native_tags'] += sum(t in native_ids for t in accepted)
        self.counts['assisted_tags'] += sum(t not in native_ids for t in accepted)
        if not accepted: return np.zeros((0,1,3)),np.zeros((0,1,2)),[]
        return np.concatenate([board.points[t] for t in accepted]).reshape(-1,1,3), np.concatenate(points).reshape(-1,1,2),accepted


def gradient_corner(gray, p, gradients, max_shift_px=1.5):
    """Same local fit as yesterday, reusing the frame's Sobel images."""
    gx, gy = gradients
    result = p.copy(); accepted = []
    offsets = np.linspace(-1.5, 1.5, 13); step = offsets[1]-offsets[0]
    for i, c in enumerate(p):
        lines = []
        for j in [(i-1) % 4, (i+1) % 4]:
            direction = p[j]-c; length = np.linalg.norm(direction); direction /= max(length, 1e-9)
            normal = np.array([-direction[1], direction[0]])
            distances = np.linspace(2, min(10, length*.3), 12)
            sample = c+distances[:, None, None]*direction+offsets[None, :, None]*normal
            mx, my = sample[..., 0].astype('float32'), sample[..., 1].astype('float32')
            strength = np.abs(cv2.remap(gx, mx, my, cv2.INTER_CUBIC)*normal[0]+cv2.remap(gy, mx, my, cv2.INTER_CUBIC)*normal[1])
            peaks = strength.argmax(1); keep = (peaks > 0) & (peaks < len(offsets)-1)
            if keep.sum() < 6:
                break
            a, b = np.arange(len(peaks))[keep], peaks[keep]
            left, mid, right = strength[a, b-1], strength[a, b], strength[a, b+1]
            den = left-2*mid+right
            delta = np.clip(.5*(left-right)/np.where(np.abs(den) > 1e-8, den, -1e-8), -.5, .5)
            points = c+distances[keep, None]*direction+(offsets[b]+delta*step)[:, None]*normal
            lines.append(cv2.fitLine(points.astype('float32'), cv2.DIST_HUBER, 0, .001, .001).ravel())
        good = False
        if len(lines) == 2:
            a, b = lines; M = np.column_stack((a[:2], -b[:2]))
            if abs(np.linalg.det(M)) > .15:
                q = a[2:]+np.linalg.solve(M, b[2:]-a[2:])[0]*a[:2]
                if np.isfinite(q).all() and (max_shift_px is None or np.linalg.norm(q-c) <= max_shift_px):
                    result[i] = q; good = True
        accepted.append(good)
    return result, accepted

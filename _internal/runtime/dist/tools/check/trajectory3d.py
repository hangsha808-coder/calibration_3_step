"""Render an ORB-SLAM3 trajectory as an interactive 3D page - no external libraries.

Why this file is hand-rolled WebGL
----------------------------------
The first version pulled three.js from a CDN. That works on a normal browser but
fails silently in embedded preview panes and on machines with a restricted proxy,
and the failure mode is a blank white page - which reads as "the tool is broken"
rather than "the CDN was blocked". Everything needed here (a line strip, point
sprites, a grid, an orbit camera) is a few hundred lines of raw WebGL, so there is
nothing to fetch and nothing to fail.

Why the axes are scaled independently
-------------------------------------
A hand-held sweep is typically much flatter than it is wide: this dataset spans
1.02 m in X, 1.29 m in Z, but only 0.16 m in Y. Scaling all axes by one factor -
the obvious "fit the longest side" approach - turns the Y extent into a couple of
pixels and the path looks like a flat scribble. That is what made the earlier
plot read as "not 3D". Each axis now gets its own factor so the shape is legible,
and the panel states the true extents so the exaggeration is never mistaken for
data.

Input is ORB-SLAM3's EuRoC output: `ts tx ty tz qx qy qz qw` per line.

Usage
    python trajectory3d.py <run-dir-or-txt> [-o out.html]
    python trajectory3d.py --batch <slams-dir>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

CANDIDATES = ("KeyFrameTrajectory.txt", "CameraTrajectory.txt",
              "keyframes_euroc.txt", "trajectory_euroc.txt",
              "trajectory.txt")


def find_traj(path: Path) -> Path | None:
    if path.is_file():
        return path
    for name in CANDIDATES:
        p = path / name
        if p.is_file():
            return p
        hits = sorted(path.rglob(name))
        if hits:
            return hits[0]
    for p in sorted(path.rglob("*.txt")):
        try:
            with open(p, encoding="utf-8", errors="replace") as fh:
                first = next((ln for ln in fh if ln.strip() and not ln.startswith("#")), "")
            if len(first.split()) == 8:
                return p
        except OSError:
            continue
    return None


def load_traj(p: Path) -> list[dict]:
    out = []
    with open(p, encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            parts = ln.split()
            if len(parts) < 8 or ln.lstrip().startswith("#"):
                continue
            try:
                out.append({
                    "t": float(parts[0]),
                    "x": float(parts[1]), "y": float(parts[2]), "z": float(parts[3]),
                    "qx": float(parts[4]), "qy": float(parts[5]),
                    "qz": float(parts[6]), "qw": float(parts[7]),
                })
            except ValueError:
                continue
    return out


def stats(pts: list[dict]) -> dict:
    if not pts:
        return {}
    xs = [p["x"] for p in pts]
    ys = [p["y"] for p in pts]
    zs = [p["z"] for p in pts]
    length = sum(math.dist((a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"]))
                 for a, b in zip(pts, pts[1:]))
    ext = [max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)]
    t = [p["t"] for p in pts]
    dur = (t[-1] - t[0]) / 1e9 if t[-1] > 1e7 else t[-1] - t[0]
    return {"n": len(pts), "length": length, "ext": ext,
            "min": [min(xs), min(ys), min(zs)],
            "max": [max(xs), max(ys), max(zs)],
            "span": max(ext), "duration": dur}


def build_html(pts: list[dict], st: dict, title: str, src: str) -> str:
    # normalise each axis to [-1, 1] independently; a flat axis keeps its shape
    cx = [(st["min"][i] + st["max"][i]) / 2 for i in range(3)]
    half = [max(e / 2, 1e-6) for e in st["ext"]]
    norm = [[(p["x"] - cx[0]) / half[0],
             (p["y"] - cx[1]) / half[1],
             (p["z"] - cx[2]) / half[2]] for p in pts]
    payload = json.dumps({"pts": norm,
                          "ext": st["ext"],
                          "flat": [i for i, e in enumerate(st["ext"]) if e < 0.05 * st["span"]]})

    verdict = ("extent below 5 cm - ORB-SLAM3 would not initialise"
               if st["span"] < 0.05 else "path is workable")
    cls = "bad" if st["span"] < 0.05 else "ok"
    flat_note = ""
    if st["ext"][1] < 0.2 * st["span"]:
        flat_note = ("Y is much flatter than X/Z - each axis is scaled separately here, "
                     "so the vertical shape is visible but exaggerated.")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
 :root{{--bg:#0d1016;--panel:#151a22;--fg:#e8ecf4;--dim:#8b95a8;--ok:#3fb950;--bad:#f85149;--accent:#4d8dff}}
 *{{box-sizing:border-box}}
 body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;overflow:hidden}}
 header{{padding:14px 20px;border-bottom:1px solid #232936;display:flex;align-items:baseline;gap:14px}}
 h1{{margin:0;font-size:16px;font-weight:600}}
 .sub{{color:var(--dim);font-size:12px}}
 .wrap{{display:flex;height:calc(100vh - 52px)}}
 /* A flex child defaults to min-width:auto, which for a canvas means its
    attribute width (300px) - so the canvas refused to shrink and pushed the
    panel out of the viewport entirely. min-width:0 + width:100% is what lets
    flex actually size it. */
 #gl{{flex:1 1 auto;min-width:0;width:100%;height:100%;display:block;cursor:grab}}
 #gl:active{{cursor:grabbing}}
 aside{{width:290px;flex:0 0 290px;border-left:1px solid #232936;background:var(--panel);
       padding:16px;overflow:auto}}
 .k{{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.05em;margin-top:12px}}
 .v{{font-variant-numeric:tabular-nums;font-size:15px}}
 .verdict{{padding:8px 10px;border-radius:6px;font-weight:600;font-size:13px;margin-bottom:6px}}
 .verdict.ok{{background:rgba(63,185,80,.14);color:var(--ok)}}
 .verdict.bad{{background:rgba(248,81,73,.14);color:var(--bad)}}
 .row{{display:flex;justify-content:space-between;font-variant-numeric:tabular-nums;padding:2px 0}}
 .row span:first-child{{color:var(--dim)}}
 .note{{margin-top:14px;padding:8px 10px;background:rgba(77,141,255,.1);border-left:3px solid var(--accent);
        font-size:12px;line-height:1.5;color:#b9c6dd}}
 .tip{{margin-top:14px;color:var(--dim);font-size:12px;line-height:1.6}}
 button{{background:#222a36;color:var(--fg);border:1px solid #2f3949;border-radius:5px;
         padding:5px 9px;font-size:12px;cursor:pointer;margin:8px 4px 0 0}}
 button:hover{{background:#2b3543}}
 .legend{{display:flex;gap:14px;margin-top:10px;font-size:12px;color:var(--dim)}}
 .dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;vertical-align:middle}}
</style></head>
<body>
<header><h1>{title}</h1><span class="sub">{src}</span></header>
<div class="wrap">
  <canvas id="gl"></canvas>
  <aside>
    <div class="verdict {cls}">{verdict}</div>
    <div class="k">Poses</div><div class="v">{st['n']}</div>
    <div class="k">Path length</div><div class="v">{st['length']:.2f} m</div>
    <div class="k">Duration</div><div class="v">{st['duration']:.1f} s</div>
    <div class="k">Extent</div>
    <div class="row"><span>X</span><span>{st['ext'][0]:.3f} m</span></div>
    <div class="row"><span>Y</span><span>{st['ext'][1]:.3f} m</span></div>
    <div class="row"><span>Z</span><span>{st['ext'][2]:.3f} m</span></div>
    <div class="legend">
      <span><i class="dot" style="background:#f85149"></i>start</span>
      <span><i class="dot" style="background:#3fb950"></i>end</span>
    </div>
    <button onclick="resetView()">Reset view</button>
    <button onclick="toggleSpin()">Auto-rotate</button>
    <button onclick="toggleGrid()">Grid</button>
    {f'<div class="note">{flat_note}</div>' if flat_note else ''}
    <div class="tip">Drag to orbit, wheel to zoom, right-drag or shift-drag to pan.
      Each axis is normalised to its own extent so a flat path is still readable;
      the panel gives the true metres.</div>
  </aside>
</div>
<script>
const DATA = {payload};
const cvs = document.getElementById('gl');
const gl = cvs.getContext('webgl', {{antialias:true, alpha:false}});
if (!gl) {{
  document.body.innerHTML = '<p style="padding:2em;color:#f85149">WebGL is unavailable in this viewer.</p>';
  throw new Error('no webgl');
}}

// ---------- tiny matrix helpers (column-major, WebGL order) ----------
const M4 = {{
  ident: () => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
  mul(a,b) {{
    const o = new Float32Array(16);
    for (let i=0;i<4;i++) for (let j=0;j<4;j++) {{
      let s=0; for (let k=0;k<4;k++) s += a[k*4+j]*b[i*4+k];
      o[i*4+j]=s;
    }}
    return o;
  }},
  persp(fovy, aspect, near, far) {{
    const f = 1/Math.tan(fovy/2), nf = 1/(near-far);
    return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
  }},
  lookAt(eye, ctr, up) {{
    const z = norm(sub(eye,ctr)), x = norm(cross(up,z)), y = cross(z,x);
    return new Float32Array([
      x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
      -dot(x,eye),-dot(y,eye),-dot(z,eye),1]);
  }}
}};
const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const norm=a=>{{const l=Math.hypot(...a)||1;return [a[0]/l,a[1]/l,a[2]/l];}};

// ---------- shaders ----------
const VS = `
attribute vec3 aPos; attribute vec3 aCol; attribute float aSize;
uniform mat4 uMVP; uniform float uPointScale;
varying vec3 vCol;
void main() {{
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_PointSize = aSize * uPointScale;
  vCol = aCol;
}}`;
const FS = `
precision mediump float; varying vec3 vCol;
uniform float uPoint;
void main() {{
  if (uPoint > 0.5) {{                       // round sprite, soft edge
    vec2 d = gl_PointCoord - vec2(0.5);
    if (dot(d,d) > 0.25) discard;
  }}
  gl_FragColor = vec4(vCol, 1.0);
}}`;

function prog(vs, fs) {{
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]) {{
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }}
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}}
const P = prog(VS, FS);
const loc = {{
  aPos: gl.getAttribLocation(P,'aPos'), aCol: gl.getAttribLocation(P,'aCol'),
  aSize: gl.getAttribLocation(P,'aSize'),
  uMVP: gl.getUniformLocation(P,'uMVP'), uPoint: gl.getUniformLocation(P,'uPoint'),
  uScale: gl.getUniformLocation(P,'uPointScale'),
}};

function buffer(arr) {{
  const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW); return b;
}}
function draw(buf, count, mode, color, pointMode, size) {{
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.enableVertexAttribArray(loc.aPos);
  gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);
  gl.disableVertexAttribArray(loc.aCol);
  gl.vertexAttrib3f(loc.aCol, color[0], color[1], color[2]);
  gl.disableVertexAttribArray(loc.aSize);
  gl.vertexAttrib1f(loc.aSize, size || 1);
  gl.uniform1f(loc.uPoint, pointMode ? 1 : 0);
  gl.drawArrays(mode, 0, count);
}}

// ---------- geometry ----------
const pts = DATA.pts;
const lineBuf = buffer(pts.flat());
const dotBuf  = buffer(pts.flat());
const startBuf = buffer(pts[0]);
const endBuf   = buffer(pts[pts.length-1]);

// grid on the XZ plane + three axis lines, all in normalised space
const grid = [], axes = [];
const G = 10, step = 2/G;
for (let i=0;i<=G;i++) {{
  const t = -1 + i*step;
  grid.push(t,-1,-1,  t,-1,1);      // lines along Z at fixed X
  grid.push(-1,-1,t,  1,-1,t);      // lines along X at fixed Z
}}
axes.push(0,0,0, 1.35,0,0);         // X red
axes.push(0,0,0, 0,1.35,0);         // Y green
axes.push(0,0,0, 0,0,1.35);         // Z blue
const gridBuf = buffer(grid), axisBuf = buffer(axes);

// ---------- camera state ----------
// Distance is derived from the data, not hard-coded: the normalised points fill a
// cube of half-diagonal sqrt(3) ~ 1.73, and a 45 deg vertical fov needs roughly
// 1.73 / tan(22.5) ~ 4.2 just to fit that diagonal. Add margin for the dot
// sprites and a portrait viewport, and the first frame shows the whole path
// instead of clipping the start marker off-screen.
const FIT = (() => {{
  let r = 0;
  for (const p of pts) r = Math.max(r, Math.hypot(p[0], p[1], p[2]));
  const vfov = Math.PI / 4;
  const need = (r || 1) / Math.tan(vfov / 2);
  const aspect = (cvs.clientWidth || 1) / (cvs.clientHeight || 1);
  // narrow viewports constrain horizontally, so widen the radius when aspect < 1
  const wide = aspect < 1 ? need / aspect : need;
  return Math.max(2.6, Math.max(need, wide) * 1.5);
}})();
let cam = {{theta: 0.9, phi: 1.05, dist: FIT, target: [0,0,0]}};
let spin = false, showGrid = true;
function resetView() {{ cam = {{theta:0.9, phi:1.05, dist:FIT, target:[0,0,0]}}; spin = false; }}

let drag = null, last = {{x:0,y:0}};
cvs.addEventListener('mousedown', e => {{ drag = e.button === 2 || e.shiftKey ? 'pan' : 'orbit'; last = {{x:e.clientX,y:e.clientY}}; }});
window.addEventListener('mouseup', () => drag = null);
window.addEventListener('contextmenu', e => e.preventDefault());
window.addEventListener('mousemove', e => {{
  if (!drag) return;
  const dx = e.clientX - last.x, dy = e.clientY - last.y;
  last = {{x:e.clientX, y:e.clientY}};
  if (drag === 'orbit') {{
    cam.theta -= dx * 0.008;
    cam.phi = Math.max(0.06, Math.min(Math.PI - 0.06, cam.phi - dy * 0.008));
  }} else {{
    const s = cam.dist * 0.0016;
    cam.target[0] -= (Math.cos(cam.theta) * dx) * s;
    cam.target[2] += (Math.sin(cam.theta) * dx) * s;
    cam.target[1] += dy * s;
  }}
}});
cvs.addEventListener('wheel', e => {{
  e.preventDefault();
  cam.dist = Math.max(1.2, Math.min(20, cam.dist * (1 + Math.sign(e.deltaY) * 0.1)));
}}, {{passive:false}});

function toggleSpin() {{ spin = !spin; }}
function toggleGrid() {{ showGrid = !showGrid; }}

function resize() {{
  const dpr = Math.min(devicePixelRatio || 1, 2);
  cvs.width = cvs.clientWidth * dpr; cvs.height = cvs.clientHeight * dpr;
  gl.viewport(0, 0, cvs.width, cvs.height);
}}
new ResizeObserver(resize).observe(cvs);
resize();

let prev = performance.now();
function frame(now) {{
  const dt = Math.min((now - prev) / 1000, 0.05); prev = now;
  if (spin) cam.theta += dt * 0.35;

  const eye = [
    cam.target[0] + cam.dist * Math.sin(cam.phi) * Math.cos(cam.theta),
    cam.target[1] + cam.dist * Math.cos(cam.phi),
    cam.target[2] + cam.dist * Math.sin(cam.phi) * Math.sin(cam.theta),
  ];
  const proj = M4.persp(Math.PI/4, cvs.width/cvs.height, 0.05, 100);
  const view = M4.lookAt(eye, cam.target, [0,1,0]);
  const mvp = M4.mul(proj, view);

  gl.clearColor(0.051, 0.063, 0.086, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.useProgram(P);
  gl.uniformMatrix4fv(loc.uMVP, false, mvp);
  gl.uniform1f(loc.uScale, cvs.height / 900 * 4.5);

  if (showGrid) {{
    draw(gridBuf, G*4+4, gl.LINES, [0.12,0.15,0.19], false, 1);
    const seg = 6;
    for (let i=0;i<3;i++) {{
      gl.bindBuffer(gl.ARRAY_BUFFER, axisBuf);
      gl.enableVertexAttribArray(loc.aPos);
      gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, i*8*4);
      gl.disableVertexAttribArray(loc.aCol); gl.disableVertexAttribArray(loc.aSize);
      gl.vertexAttrib1f(loc.aSize, 1);
      gl.uniform1f(loc.uPoint, 0);
      gl.vertexAttrib3f(loc.aCol, i===0?0.85:0.2, i===1?0.85:0.2, i===2?0.85:0.2);
      gl.drawArrays(gl.LINES, 0, 2);
    }}
  }}

  draw(lineBuf, pts.length, gl.LINE_STRIP, [0.30,0.55,1.0], false, 1);
  draw(dotBuf, pts.length, gl.POINTS, [0.62,0.68,0.78], true, 2.2);
  draw(startBuf, 1, gl.POINTS, [0.97,0.32,0.29], true, 9);
  draw(endBuf, 1, gl.POINTS, [0.25,0.73,0.31], true, 9);

  requestAnimationFrame(frame);
}}
requestAnimationFrame(frame);
</script>
</body></html>
"""


def render_one(target: Path, out: Path | None) -> int:
    traj = find_traj(target)
    if not traj:
        print(f"[skip] no trajectory under {target}")
        return 1
    pts = load_traj(traj)
    if not pts:
        print(f"[skip] {traj.name}: no parsable rows")
        return 1
    st = stats(pts)
    html_doc = build_html(pts, st, f"Trajectory - {target.name}", traj.name)
    out = out or (target if target.is_dir() else target.parent) / "trajectory3d.html"
    out.write_text(html_doc, encoding="utf-8")
    ext = st["ext"]
    print(f"[ok] {out}  ({st['n']} poses, {st['length']:.2f} m, "
          f"extent X{ext[0]:.2f} Y{ext[1]:.2f} Z{ext[2]:.2f} m)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ORB-SLAM3 trajectory -> interactive 3D html")
    ap.add_argument("target", nargs="?")
    ap.add_argument("-o", "--out", default="")
    ap.add_argument("--batch", default="")
    args = ap.parse_args(argv)

    if args.batch:
        root = Path(args.batch)
        runs = [p for p in sorted(root.iterdir()) if p.is_dir()]
        done = sum(render_one(r, None) == 0 for r in runs)
        print(f"\n{done}/{len(runs)} runs converted")
        return 0 if done else 1
    if not args.target:
        ap.print_help()
        return 2
    return render_one(Path(args.target), Path(args.out) if args.out else None)


if __name__ == "__main__":
    raise SystemExit(main())

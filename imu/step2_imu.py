"""SOL static IMU calibration with stricter stillness gates."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from common import (choose_result_directory, default_identifier, device_serial, prepare_imu,
                    read_yaml, result_directory, validate_imu, validate_session, write_yaml)


def _skip_initial_seconds(prepared:Path, seconds:float) -> dict:
    seconds=float(seconds)
    if seconds<=0:
        return {"skip_first_s":0.0,"removed_samples":0}
    paths=[prepared/"gyro_head.csv",prepared/"acc_head.csv"]
    tables=[]
    for path in paths:
        with path.open("r",encoding="utf-8-sig",newline="") as stream:
            reader=csv.reader(stream); header=next(reader); rows=list(reader)
        if not rows:
            raise ValueError(f"{path}: no IMU samples")
        tables.append((path,header,rows))
    start_ns=int(tables[0][2][0][0]); cutoff_ns=start_ns+int(round(seconds*1e9))
    removed=[]
    for path,header,rows in tables:
        kept=[row for row in rows if int(row[0])>=cutoff_ns]
        if len(kept)<100:
            raise ValueError(f"{path}: fewer than 100 samples remain after skipping {seconds:g} s")
        with path.open("w",encoding="utf-8",newline="") as stream:
            writer=csv.writer(stream); writer.writerow(header); writer.writerows(kept)
        removed.append(len(rows)-len(kept))
    if len(set(removed))!=1:
        raise ValueError("gyro and accelerometer removal counts differ")
    return {"skip_first_s":seconds,"cutoff_timestamp_ns":cutoff_ns,
            "removed_samples":removed[0],"retained_samples":len(tables[0][2])-removed[0]}


def calibrate(session:Path,skip_first_s:float=0.0,output:Path|None=None):
    import calibrate_imu
    import calibrate_windows
    started=time.perf_counter()
    info=validate_session(session,cameras=False,imu=True)
    out=result_directory("imu",output)
    prepared=out/"work"/"imu_input"
    prepare_imu(prepared,info)
    preprocessing=_skip_initial_seconds(prepared,skip_first_s)
    # The production stillness gate is 0.025 rad/s and 0.035 m/s².
    calibrate_imu.STATIC_GYRO_RAD_S=.015
    calibrate_imu.STATIC_ACC_STD=.025
    calibrate_imu.STATIC_MIN_S=.3
    report=calibrate_imu.run_imu_calibration(
        prepared,out/"work"/"imu_solver",quiet=False,accel_pose_prior="six_face"
    )
    if report is None:
        raise ValueError("IMU solver returned no report")
    static=report.get("static") or {}
    accel=report.get("accel_scale_misalignment") or {}
    gravity_rms=float(accel.get("gravity_rms_m_s2") or float("inf"))
    gravity_max=float(accel.get("gravity_max_m_s2") or float("inf"))
    cleanup=report.get("accel_static_cleanup") or {}
    face_coverage=int(cleanup.get("pose_clusters") or 0)
    qualified=bool(static.get("has_static")) and float(static.get("seconds") or 0)>=5 \
              and accel.get("status")=="ok" and report.get("gyro_bias") is not None \
              and gravity_rms<=.02 and gravity_max<=.05 and face_coverage==6 \
              and not cleanup.get("missing_faces")
    removed=set(map(int,cleanup.get("removed_window_indices") or []))
    removed_windows=[]
    for index,segment in enumerate(report.get("static_segments") or []):
        if index in removed:
            reason=("off_axis_static_window" if index in set(map(int,cleanup.get("off_axis_window_indices") or []))
                    else "within_face_accelerometer_vector_outlier")
            removed_windows.append({"window_index":index,
                "reason":reason,**segment})
    cleanup=dict(cleanup,removed_windows=removed_windows,
                 retained_windows=max(0,int(static.get("windows") or 0)-len(removed)))
    evaluation={"qualified":qualified,"source":str(session),"static":static,
        "accelerometer_fit":accel,"accelerometer_static_cleanup":cleanup,
        "allan":report.get("allan"),"rate_hz":report.get("rate_hz"),
        "warnings":report.get("warnings") or [],"preprocessing":preprocessing,
        "requirements":{"static_seconds_min":5,
        "gyro_threshold_rad_s":.015,"accel_spread_threshold_m_s2":.025,"minimum_static_window_s":.3,
        "accelerometer_status":"ok","six_face_prior":True,"required_faces":6,
        "gravity_rms_max_m_s2":.02,"gravity_absolute_max_m_s2":.05},
        "seconds":round(time.perf_counter()-started,3)}
    out.mkdir(exist_ok=True)
    (out/"imu_evaluation.json").write_text(json.dumps(evaluation,ensure_ascii=False,indent=2,
        default=lambda value:np.asarray(value).tolist()),encoding="utf-8")
    if not qualified:
        raise ValueError("IMU static data did not pass the stricter gate; see result/imu_evaluation.json")
    calibrate_windows.write_imu_intrinsics(out/"imu.yaml",report,str(session))
    parameters=read_yaml(out/"imu.yaml")
    parameters["device_serial"]=device_serial(session)
    write_yaml(out/"imu.yaml",parameters)
    validate_imu(out/"imu.yaml")
    print(f"Step2 complete: {out}",flush=True)
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session",type=Path)
    parser.add_argument("--output",type=Path,help="output directory; default: project/result/imu")
    parser.add_argument("--identifier",help="device/data identifier used under result/")
    parser.add_argument("--skip-first-s",type=float,default=0.0,
                        help="exclude the initial thermal-stabilization interval")
    args=parser.parse_args(argv)
    try:
        session=args.session
        if session is None:
            import tkinter as tk
            from tkinter import filedialog
            root=tk.Tk();root.withdraw()
            selected=filedialog.askdirectory(title="Step2: select SOL static IMU recording folder",parent=root)
            if not selected:return 0
            session=Path(selected)
            output=choose_result_directory("imu",session,root)
            root.destroy()
            if output is None:return 0
        else:
            output=args.output or result_directory("imu",identifier=args.identifier or default_identifier(session))
        calibrate(session,args.skip_first_s,output)
        return 0
    except Exception as exc:
        print(f"Step2 failed: {exc}",file=sys.stderr)
        if args.session is None:
            from tkinter import messagebox
            messagebox.showerror("Step2 failed",str(exc))
        return 1


if __name__=="__main__":
    raise SystemExit(main())

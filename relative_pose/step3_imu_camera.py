"""Upload SOL motion take with local camera/IMU parameters and collect cloud pose."""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import re
import shutil
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _folder in (PROJECT_ROOT / "_internal", PROJECT_ROOT / "camera", PROJECT_ROOT / "imu", PROJECT_ROOT / "_internal" / "runtime" / "dist", PROJECT_ROOT / "_internal" / "runtime" / "dist" / "tools" / "calib"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import numpy as np

from common import (DIST, check_matrix, choose_result_directory, default_identifier, device_serial,
                    prepare_camera, prepare_imu, read_yaml, result_directory, validate_camera,
                    validate_imu, validate_session, write_yaml)
import calib_jobs
import bundle_core as core
from common import result_directory
from reporting import record_result


QUALITY_LIMITS = {
    "reprojection_mean_px": 2.0,
    "gyroscope_mean_rad_s": 0.01,
    "accelerometer_mean_m_s2": 0.2,
    "camera_timeshift_delta_s": 0.005,
}


def step3_sampling_policy(serial: str | None, info: dict) -> dict:
    """Choose the validated server sampling rate without changing unknown devices."""
    observed_fps = max(
        1e9 / np.median(np.diff(info[f"cam{i}"]["stamps"])) for i in (0, 1)
    )
    default_fps = max(30, math.ceil(observed_fps))
    resolutions = [list(map(int, info[f"cam{i}"]["size"])) for i in (0, 1)]
    tested_sol_family = bool(
        serial
        and re.fullmatch(r"B1SOL00P60726\d{4}", str(serial).upper())
        and resolutions == [[1360, 1360], [1360, 1360]]
    )
    if tested_sol_family:
        return {
            "name": "validated_sol_1360x1360_10fps",
            "requested_fps": 10,
            "observed_fps": float(observed_fps),
            "qualification": "SOL 0403, 0447 and independent 0499 quality/time validation",
        }
    return {
        "name": "source_rate_compatibility",
        "requested_fps": int(default_fps),
        "observed_fps": float(observed_fps),
        "qualification": "unvalidated device family; preserve existing submission behavior",
    }


def correct_prepared_camera_timestamps(prepared: Path, correction_s: float) -> None:
    """Move camera capture stamps onto the IMU clock without changing frame order."""
    correction_s = float(correction_s)
    if not math.isfinite(correction_s) or abs(correction_s) > 1.0:
        raise ValueError("camera timestamp correction must be finite and within +/-1 second")
    if correction_s == 0.0:
        return
    correction_ns = int(round(correction_s * 1e9))
    for name in ("rgb_left_camera.csv", "rgb_right_camera.csv"):
        path = prepared / name
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            fields = reader.fieldnames
        if not fields or "timestamp_ns" not in fields or not rows:
            raise ValueError(f"{path}: camera timestamp table is empty or malformed")
        previous = None
        for row in rows:
            stamp = int(row["timestamp_ns"]) + correction_ns
            if previous is not None and stamp <= previous:
                raise ValueError(f"{path}: corrected camera timestamps are not strictly increasing")
            row["timestamp_ns"] = str(stamp)
            previous = stamp
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def session_clock_correction(session: Path) -> dict | None:
    manifest = session / "manifest.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    correction = data.get("camera_clock_correction")
    if correction is None:
        return None
    required = ("reference_timestamp_ns", "intercept_s", "drift_s_per_s", "convention")
    if not isinstance(correction, dict) or any(key not in correction for key in required):
        raise ValueError(f"{manifest}: malformed camera_clock_correction")
    values = (float(correction["intercept_s"]), float(correction["drift_s_per_s"]))
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{manifest}: non-finite camera clock correction")
    return {
        "reference_timestamp_ns": int(correction["reference_timestamp_ns"]),
        "intercept_s": values[0],
        "drift_s_per_s": values[1],
        "convention": str(correction["convention"]),
    }


def local_camera_params(camera:dict) -> dict:
    output={}
    for index,channel in enumerate(("rgb0","rgb1")):
        cam=camera["camera"][f"cam{index}"]
        output[channel]={"resolutions":[{"resolution":cam["resolution"],
            "equidistant":{"intrinsics":cam["intrinsics"],"distortion_coeffs":cam["distortion_coeffs"]}}],
            "rostopic":f"/{channel}/image_raw"}
        if index:
            output[channel]["T_cn_cnm1"]=cam["T_cn_cnm1"]
    return output


def pose_reference(prior_file:Path,camera:dict,serial:str|None) -> dict:
    prior=read_yaml(prior_file)
    prior_serial=prior.get("device_serial")
    if prior_serial and serial and prior_serial!=serial:
        raise ValueError(f"pose prior device serial {prior_serial} differs from Step3 {serial}")
    output={"sn":prior_serial or serial,"pose_source":str(prior_file.resolve())}
    local=local_camera_params(camera)
    for index,role in enumerate(("rgb0","rgb1")):
        source=(prior.get("camera") or {}).get(f"cam{index}") or {}
        T=check_matrix(source.get("T_cam_imu"),f"pose prior cam{index}.T_cam_imu")
        inverse=check_matrix(source.get("T_imu_cam"),f"pose prior cam{index}.T_imu_cam")
        if not np.allclose(inverse,np.linalg.inv(T),atol=1e-5):
            raise ValueError(f"pose prior cam{index} forward/inverse transforms disagree")
        shift=source.get("timeshift_cam_imu_s")
        if shift is None or not math.isfinite(float(shift)) or abs(float(shift))>1:
            raise ValueError(f"pose prior cam{index} has invalid time shift")
        block=local[role]
        block["T_cam_imu"]=T.tolist()
        block["T_imu_cam"]=inverse.tolist()
        block["timeshift_cam_imu"]=float(shift)
        output[role]=block
    return output


def validate_step3_camera(path:Path) -> dict:
    data=validate_camera(path)
    for key in ("cam0","cam1"):
        cam=data["camera"][key]
        if cam["camera_model"]!="pinhole" or cam["distortion_model"]!="equidistant":
            raise ValueError(f"Step3 supports pinhole + equidistant only; {key} uses {cam['distortion_model']}")
    return data


def validate_evaluations(camera_file:Path,imu_file:Path):
    camera_eval=camera_file.with_name("camera_evaluation.json")
    imu_eval=imu_file.with_name("imu_evaluation.json")
    if not camera_eval.is_file() or not imu_eval.is_file():
        raise ValueError("Step1 camera_evaluation.json and Step2 imu_evaluation.json must accompany the YAML files")
    c=json.loads(camera_eval.read_text(encoding="utf-8-sig"))
    i=json.loads(imu_eval.read_text(encoding="utf-8-sig"))
    for key in ("cam0","cam1"):
        metric=((c.get("mono") or {}).get(key) or {}).get("heldout_px") or {}
        rms=metric.get("rms")
        if int(metric.get("n") or 0)<64 or rms is None or not math.isfinite(float(rms)) or float(rms)>3:
            raise ValueError(f"Step1 {key} held-out reprojection quality is insufficient")
    stereo=c.get("stereo") or {}
    if int(stereo.get("training_pairs") or 0)<12 or int(stereo.get("heldout_pairs") or 0)<3:
        raise ValueError("Step1 stereo training/validation pairs are insufficient")
    cross=stereo.get("heldout_cross_projection") or {}
    for key in ("cam0_pose_to_cam1_px","cam1_pose_to_cam0_px"):
        metric=cross.get(key) or {}
        rms=metric.get("rms")
        if int(metric.get("n") or 0)<64 or rms is None or not math.isfinite(float(rms)) or float(rms)>5:
            raise ValueError(f"Step1 stereo {key} quality is insufficient")
    if i.get("qualified") is not True:
        raise ValueError("Step2 IMU evaluation did not qualify")


def validate_cloud_chain(local:dict,cloud:dict):
    for key in ("cam0","cam1"):
        if not isinstance(cloud.get(key),dict):
            raise ValueError(f"cloud result missing {key}")
        c=cloud[key]
        if list(map(int,c.get("resolution") or []))!=list(map(int,local["camera"][key]["resolution"])):
            raise ValueError(f"cloud {key} resolution differs from local calibration")
        if c.get("camera_model")!="pinhole" or c.get("distortion_model")!="equidistant":
            raise ValueError(f"cloud {key} changed camera model")
        for field in ("intrinsics","distortion_coeffs"):
            a=np.asarray(c.get(field),float)
            b=np.asarray(local["camera"][key][field],float)
            if a.shape!=b.shape or not np.allclose(a,b,rtol=1e-5,atol=1e-5):
                raise ValueError(f"cloud {key} changed locked {field}")
    cloud_stereo=check_matrix(cloud["cam1"].get("T_cn_cnm1"),"cloud T_cam1_cam0")
    local_stereo=check_matrix(local["stereo"]["T_cam1_cam0"],"local T_cam1_cam0")
    if not np.allclose(cloud_stereo,local_stereo,atol=1e-4):
        raise ValueError("cloud result changed locked stereo extrinsics")
    for key in ("cam0","cam1"):
        check_matrix(cloud[key].get("T_cam_imu"),f"cloud {key}.T_cam_imu")
        value=cloud[key].get("timeshift_cam_imu")
        if value is None or not math.isfinite(float(value)) or abs(float(value))>1:
            raise ValueError(f"cloud {key}: invalid timeshift_cam_imu")
    left=check_matrix(cloud["cam0"]["T_cam_imu"],"cloud cam0 pose")
    right=check_matrix(cloud["cam1"]["T_cam_imu"],"cloud cam1 pose")
    if not np.allclose(right,local_stereo@left,atol=1e-3):
        raise ValueError("cloud camera-IMU transforms contradict locked stereo pose")


def evaluate_cloud_quality(cloud_dir:Path,cloud:dict) -> dict:
    pattern=re.compile(
        r"^\s*(Reprojection error|Gyroscope error|Accelerometer error)\s*"
        r"\(([^)]+)\)\s*\[([^]]+)\]:\s*mean\s+([-+\deE.]+),\s*"
        r"median\s+([-+\deE.]+),\s*std:\s*([-+\deE.]+)",re.I)
    residuals=[]
    for report in sorted(cloud_dir.rglob("results-*.txt")):
        for line in report.read_text(encoding="utf-8",errors="replace").splitlines():
            match=pattern.match(line)
            if match:
                residuals.append({"metric":match[1].lower(),"sensor":match[2],
                    "unit":match[3],"mean":float(match[4]),"median":float(match[5]),
                    "std":float(match[6])})
    reprojection={row["sensor"]:row for row in residuals
                  if row["metric"]=="reprojection error"}
    gyroscope=next((row for row in residuals if row["metric"]=="gyroscope error"),None)
    accelerometer=next((row for row in residuals if row["metric"]=="accelerometer error"),None)
    shifts={key:float(cloud[key]["timeshift_cam_imu"]) for key in ("cam0","cam1")}
    shift_delta=abs(shifts["cam0"]-shifts["cam1"])
    checks=[]
    for key in ("cam0","cam1"):
        value=(reprojection.get(key) or {}).get("mean")
        checks.append({"name":f"{key}_reprojection_mean_px","value":value,
            "limit":QUALITY_LIMITS["reprojection_mean_px"],
            "ok":value is not None and value<=QUALITY_LIMITS["reprojection_mean_px"]})
    for name,row,limit_key in (
        ("gyroscope_mean_rad_s",gyroscope,"gyroscope_mean_rad_s"),
        ("accelerometer_mean_m_s2",accelerometer,"accelerometer_mean_m_s2")):
        value=None if row is None else row["mean"]
        checks.append({"name":name,"value":value,"limit":QUALITY_LIMITS[limit_key],
            "ok":value is not None and value<=QUALITY_LIMITS[limit_key]})
    checks.append({"name":"camera_timeshift_delta_s","value":shift_delta,
        "limit":QUALITY_LIMITS["camera_timeshift_delta_s"],
        "ok":shift_delta<=QUALITY_LIMITS["camera_timeshift_delta_s"]})
    return {"schema":"step3-quality/v1","qualified":all(row["ok"] for row in checks),
        "limits":QUALITY_LIMITS,"checks":checks,"residuals":residuals,
        "timeshift_cam_imu_s":shifts,"camera_timeshift_delta_s":shift_delta}


def final_document(camera:dict,imu:dict,cloud:dict,job_id:str,key:str) -> dict:
    blocks={}
    for key_cam in ("cam0","cam1"):
        block=dict(camera["camera"][key_cam])
        T=check_matrix(cloud[key_cam]["T_cam_imu"],f"{key_cam}.T_cam_imu")
        block["T_cam_imu"]=T.tolist()
        block["T_imu_cam"]=np.linalg.inv(T).tolist()
        block["timeshift_cam_imu_s"]=float(cloud[key_cam]["timeshift_cam_imu"])
        block["timeshift_convention"]="t_imu = t_camera + timeshift_cam_imu"
        blocks[key_cam]=block
    return {"schema_version":1,"device_serial":camera.get("device_serial") or imu.get("device_serial"),
        "parameter_source":{"camera":"local Step1, locked on server",
        "imu":"local Step2","camera_imu":"cloud Kalibr imu-cam","job_id":job_id,"job_key":key},
        "board":camera["board"],"camera":blocks,"stereo":dict(camera["stereo"],locked=True),
        "imu":{k:v for k,v in imu.items() if k not in ("session","preprocessing","camera_imu")}}


def _service():
    config=json.loads((DIST/"config.json").read_text(encoding="utf-8-sig"))
    return calib_jobs.service_cfg(config.get("kalibr_service"))


def run(camera_file:Path,imu_file:Path,session:Path,progress=None,
        pose_prior_file:Path|None=None,camera_timestamp_correction_s:float=0.0,output:Path|None=None):
    progress=progress or (lambda stage,value,message:print(f"{stage}: {value:.0%} {message}",flush=True))
    camera=validate_step3_camera(camera_file)
    imu=validate_imu(imu_file)
    validate_evaluations(camera_file,imu_file)
    session=Path(session).resolve()
    info=validate_session(session,cameras=True,imu=True)
    affine_clock_correction=session_clock_correction(session)
    serial=device_serial(session)
    for label,data in (("Step1",camera),("Step2",imu)):
        if serial and data.get("device_serial") and data["device_serial"]!=serial:
            raise ValueError(f"{label} device serial {data['device_serial']} differs from Step3 {serial}")
    for camera_index in (0,1):
        key_cam=f"cam{camera_index}"
        if list(info[key_cam]["size"])!=list(camera["camera"][key_cam]["resolution"]):
            raise ValueError(f"{key_cam} video resolution differs from Step1 YAML")
    svc=_service()
    probe=calib_jobs.probe(svc)
    if not probe.get("ok"):
        raise ConnectionError(f"calibration server unavailable: {probe}")
    result=result_directory("relative_pose",output)
    local=result/"local"
    prepared=local/"prepared"
    local.mkdir(parents=True,exist_ok=True)
    shutil.copy2(camera_file,local/"camera.yaml")
    shutil.copy2(imu_file,local/"imu.yaml")
    for source,target in ((camera_file.with_name("camera_evaluation.json"),"camera_evaluation.json"),
                          (imu_file.with_name("imu_evaluation.json"),"imu_evaluation.json")):
        if source.is_file():
            shutil.copy2(source,local/target)
    progress("upload",0,"packing")
    prepare_camera(session,prepared,info)
    correct_prepared_camera_timestamps(prepared,camera_timestamp_correction_s)
    prepare_imu(prepared,info)
    chain=camera["camera"]
    write_yaml(prepared/"camchain.yaml",chain)
    write_yaml(prepared/"camera_param.yaml",local_camera_params(camera))
    write_yaml(prepared/"imu0_intrinsics.yaml",imu)
    report_file=local/"camera_evaluation.json"
    if report_file.is_file():
        shutil.copy2(report_file,prepared/"local_report.json")
    else:
        (prepared/"local_report.json").write_text(json.dumps({"target":camera["board"]}),encoding="utf-8")
    pose_mode="none"
    extra_files=[]
    if pose_prior_file is not None:
        pose_prior_file=Path(pose_prior_file).resolve()
        write_yaml(prepared/"factory_reference.yaml",
                   pose_reference(pose_prior_file,camera,serial or camera.get("device_serial")))
        pose_mode="factory"
        extra_files.append("factory_reference.yaml")
    sampling_policy=step3_sampling_policy(serial,info)
    metadata={"sn":serial or session.name,"board":camera["board"],"camera_model":"equidistant",
              "pose_initialization":pose_mode,"cameras":["rgb_left_camera","rgb_right_camera"],
              "kalibr_mode":"imu-cam","step":"imu-cam","max_frames":None,
              "camera_timestamp_correction_s":float(camera_timestamp_correction_s),
              "camera_clock_correction":affine_clock_correction,
              "max_width":max(info[f"cam{i}"]["size"][0] for i in (0,1)),
              "fps":sampling_policy["requested_fps"],
              "sampling_policy":sampling_policy}
    (prepared/"bundle.json").write_text(json.dumps({"sn":serial or session.name,"board":camera["board"],
        "camera_model":"equidistant","pose_initialization":pose_mode},ensure_ascii=False),encoding="utf-8")
    filenames=("rgb_left_camera.mp4","rgb_left_camera.csv","rgb_right_camera.mp4","rgb_right_camera.csv",
               "gyro_head.csv","acc_head.csv","camchain.yaml","camera_param.yaml","imu0_intrinsics.yaml",
               "local_report.json","bundle.json",*extra_files)
    job_key="sol-imucam-"+session.name+"-"+time.strftime("%Y%m%d%H%M%S")+"-"+uuid.uuid4().hex[:6]
    cloud_dir=result/"cloud"/job_key
    archive=local/(job_key+".zip")
    evidence=("camera.yaml","camera_evaluation.json","imu.yaml","imu_evaluation.json")
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as bundle:
        for name in filenames:
            bundle.write(prepared/name,arcname=f"{job_key}/{name}")
        for name in evidence:
            bundle.write(local/name,arcname=f"{job_key}/local/{name}")
    (local/"submission.json").write_text(json.dumps({"job_key":job_key,"metadata":metadata,
        "archive":str(archive),"files":list(filenames)+["local/"+name for name in evidence],
        "original_camera_frames":[info[f"cam{i}"]["frames"] for i in (0,1)],
        "uploaded_camera_frames":min(min(info[f"cam{i}"]["frames"],len(info[f"cam{i}"]["stamps"])) for i in (0,1))},
        ensure_ascii=False,indent=2),encoding="utf-8")
    job_id,_=calib_jobs._submit(svc,archive,metadata,
        progress=lambda sent,total:progress("upload",sent/total,"uploading"))
    progress("upload",1,"uploaded")
    progress("compute",0,"queued")
    def on_tick(body):
        fraction=float(body.get("progress") or 0)
        progress("compute",max(0,min(1,fraction)),str(body.get("message") or body.get("status") or "running"))
    final=calib_jobs._poll(svc,job_key,time.time()+float(svc.get("imucam_timeout_s") or 3600),on_tick)
    if str(final.get("status") or "").lower()!="succeeded":
        (local/"server_status.json").write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding="utf-8")
        raise RuntimeError(f"server calibration failed: {final.get('error') or final.get('status')}")
    from artifact_transfer import download_all
    download_all(core,svc,job_key,cloud_dir)
    matches=sorted(cloud_dir.rglob("camchain-imucam*.yaml"))
    if not matches:
        matches=sorted(cloud_dir.rglob("camchain-imucam*.yml"))
    if not matches:
        raise RuntimeError("server succeeded but returned no camchain-imucam YAML")
    solved=read_yaml(matches[0])
    validate_cloud_chain(camera,solved)
    combined=final_document(camera,imu,solved,job_id,job_key)
    if pose_prior_file is not None:
        combined["parameter_source"]["camera_imu"]="cloud Kalibr imu-cam; same-device prior initialization"
        combined["parameter_source"]["pose_prior"]=str(pose_prior_file)
    correction_s=float(camera_timestamp_correction_s)
    combined["parameter_source"]["camera_timestamp_correction_s"]=correction_s
    combined["parameter_source"]["camera_timestamp_correction_convention"]=(
        "corrected_camera_timestamp = recorded_camera_timestamp + correction"
    )
    if affine_clock_correction is not None:
        combined["parameter_source"]["camera_clock_correction"]=affine_clock_correction
        combined["recorded_timestamp_domain_timeshift_cam_imu_s"]={
            "status":"not scalar because recorded camera timestamps required affine correction"
        }
    else:
        combined["recorded_timestamp_domain_timeshift_cam_imu_s"]={
            key:float(solved[key]["timeshift_cam_imu"])+correction_s for key in ("cam0","cam1")
        }
    quality=evaluate_cloud_quality(cloud_dir,solved)
    quality.update({"job_id":job_id,"job_key":job_key,
                    "pose_prior":None if pose_prior_file is None else str(pose_prior_file),
                    "camera_timestamp_correction_s":correction_s,
                    "camera_timestamp_correction_convention":(
                        "corrected_camera_timestamp = recorded_camera_timestamp + correction"),
                    "camera_clock_correction":affine_clock_correction})
    if affine_clock_correction is not None:
        quality["recorded_timestamp_domain_timeshift_cam_imu_s"]={
            "status":"not scalar because recorded camera timestamps required affine correction"
        }
    else:
        quality["recorded_timestamp_domain_timeshift_cam_imu_s"]={
            key:value+correction_s for key,value in quality["timeshift_cam_imu_s"].items()
        }
    (result/"step3_quality_report.json").write_text(
        json.dumps(quality,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if not quality["qualified"]:
        rejected=result/f"calibration.rejected.{job_id}.yaml"
        write_yaml(rejected,combined)
        failed=", ".join(row["name"] for row in quality["checks"] if not row["ok"])
        raise ValueError(f"Step3 quality gate failed ({failed}); candidate retained at {rejected}")
    write_yaml(result/"calibration.yaml",combined)
    record_result("relative_pose",result)
    progress("compute",1,"completed")
    return result/"calibration.yaml"


def choose_gui(output=None):
    import tkinter as tk
    from tkinter import filedialog,messagebox,ttk
    root=tk.Tk();root.withdraw()
    cam=filedialog.askopenfilename(title="Step3: select Step1 camera.yaml",filetypes=[("YAML","*.yaml *.yml")],parent=root)
    if not cam:root.destroy();return None
    try:validate_step3_camera(Path(cam))
    except Exception as exc:
        messagebox.showerror("Invalid Step1 camera YAML",str(exc),parent=root);root.destroy();return None
    imu=filedialog.askopenfilename(title="Step3: select Step2 imu.yaml",filetypes=[("YAML","*.yaml *.yml")],parent=root)
    if not imu:root.destroy();return None
    try:
        validate_imu(Path(imu))
        validate_evaluations(Path(cam),Path(imu))
    except Exception as exc:
        messagebox.showerror("Invalid Step2 IMU YAML",str(exc),parent=root);root.destroy();return None
    folder=filedialog.askdirectory(title="Step3: select SOL motion recording folder",parent=root)
    if not folder:root.destroy();return None
    try:validate_session(Path(folder),cameras=True,imu=True)
    except Exception as exc:
        messagebox.showerror("Invalid Step3 recording",str(exc),parent=root);root.destroy();return None
    if output is None:
        output=choose_result_directory("relative_pose",Path(folder),root)
        if output is None:root.destroy();return None
    root.deiconify();root.title("Step3 camera-IMU calibration");root.resizable(False,False)
    labels={};bars={};q=queue.Queue()
    for index,(stage,title) in enumerate((("upload","Upload"),("compute","Calculation"))):
        tk.Label(root,text=title,font=("Segoe UI",11),anchor="w").grid(row=index*2,column=0,sticky="w",padx=20,pady=(16,4))
        label=tk.Label(root,text="0%",width=7,anchor="e")
        label.grid(row=index*2,column=1,padx=(0,20),pady=(16,4));labels[stage]=label
        bar=ttk.Progressbar(root,orient="horizontal",length=380,mode="determinate",maximum=100)
        bar.grid(row=index*2+1,column=0,columnspan=2,padx=20,pady=(0,16));bars[stage]=bar
    def update(stage,value,message):q.put((stage,value,message))
    def worker():
        try:q.put(("done",run(Path(cam),Path(imu),Path(folder),update,output=output),""))
        except Exception as exc:q.put(("error",str(exc),""))
    def drain():
        try:
            while True:
                stage,value,message=q.get_nowait()
                if stage in bars:
                    bars[stage]["value"]=round(float(value)*100)
                    labels[stage].config(text=f"{float(value):.0%}")
                elif stage=="done":
                    messagebox.showinfo("Step3 complete",f"Result: {value}",parent=root)
                    root.destroy();return
                elif stage=="error":
                    messagebox.showerror("Step3 failed",str(value),parent=root)
                    root.destroy();return
        except queue.Empty:pass
        root.after(100,drain)
    threading.Thread(target=worker,daemon=True).start()
    root.after(100,drain);root.mainloop()
    return True


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera",type=Path)
    parser.add_argument("--imu",type=Path)
    parser.add_argument("--session",type=Path)
    parser.add_argument("--output",type=Path,help="output directory; default: project/result/relative_pose")
    parser.add_argument("--identifier",help="device/data identifier used under result/")
    parser.add_argument("--pose-prior",type=Path,
                        help="verified same-device calibration.yaml used to initialize camera-IMU pose/time")
    parser.add_argument("--camera-timestamp-correction-s",type=float,default=0.0,
                        help="add this fixed correction to recorded camera timestamps before Step3")
    args=parser.parse_args(argv)
    if not any((args.camera,args.imu,args.session)):
        choose_gui(output=args.output);return 0
    if args.session is None:
        parser.error("--session is required for command-line calibration")
    identifier=args.identifier or default_identifier(args.session)
    args.camera=args.camera or result_directory("camera",identifier=identifier)/"camera.yaml"
    args.imu=args.imu or result_directory("imu",identifier=identifier)/"imu.yaml"
    args.output=args.output or result_directory("relative_pose",identifier=identifier)
    try:
        print(run(args.camera,args.imu,args.session,pose_prior_file=args.pose_prior,
                  camera_timestamp_correction_s=args.camera_timestamp_correction_s,output=args.output))
        return 0
    except Exception as exc:
        print(f"Step3 failed: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())

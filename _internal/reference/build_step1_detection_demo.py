"""Create representative AprilGrid detection overlays from Step1 caches."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import cv2
import numpy as np

import step1_pipeline as pipeline
from common import validate_session


def run(evaluation_path, output):
    evaluation_path=Path(evaluation_path)
    report=json.loads(evaluation_path.read_text(encoding="utf-8-sig"))
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    strides=report["sample_strides_used"]
    suffix="_stride12_plus_7" if len(strides)>1 else ""
    written=[]
    for index,value in enumerate(report["sessions"]):
        session=Path(value); info=validate_session(session,cameras=True,imu=False)
        cache=evaluation_path.parent/"detection_cache"/f"{index+1:02d}_{session.name}_severe{suffix}.json.gz"
        with gzip.open(cache,"rt",encoding="utf-8") as stream:
            records=pipeline._deserialize_records(json.load(stream)["records"])
        for camera in (0,1):
            best=max(records[camera].values(),key=lambda row:len(row.get("tags") or {}))
            holder={}
            pipeline._read_selected(info[f"cam{camera}"]["videos"],{int(best["frame"])},
                                    lambda frame,image:holder.setdefault("image",image))
            image=holder["image"]
            for tag,points in (best.get("tags") or {}).items():
                polygon=np.rint(points).astype(np.int32).reshape(-1,1,2)
                cv2.polylines(image,[polygon],True,(0,255,0),2,cv2.LINE_AA)
                center=np.mean(points,axis=0).astype(int)
                cv2.putText(image,str(tag),tuple(center),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1,cv2.LINE_AA)
            cv2.putText(image,f"S{index+1:02d} cam{camera} frame {best['frame']} | {len(best.get('tags') or {})} tags",
                        (24,42),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2,cv2.LINE_AA)
            target=output/f"S{index+1:02d}_cam{camera}_frame{best['frame']}.png"
            ok,encoded=cv2.imencode(".png",image)
            if not ok: raise RuntimeError(f"cannot encode {target}")
            target.write_bytes(encoded.tobytes()); written.append(str(target))
    return written


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--evaluation",type=Path,required=True); parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); print("\n".join(run(args.evaluation,args.output)))


if __name__=="__main__": main()

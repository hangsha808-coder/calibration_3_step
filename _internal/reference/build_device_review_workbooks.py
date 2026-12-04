"""Build metric-first E1 and SOL audit workbooks with traceable references."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import json
import math
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import Reference as ChartReference, ScatterChart, Series
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.workbook.properties import CalcProperties


HERE = Path(__file__).resolve().parent
IMAGE_SIZE = {"E1": (1920, 1280), "SOL": (1360, 1360)}
RADIAL_METRICS = ("cam0_self", "cam1_self", "cam0_to_cam1", "cam1_to_cam0")
PROFILE_CONTEXT = {
    "E1": "GF-E1，1920×1280；manifest 中 E1-000000 为占位符，须核验实际设备号。",
    "SOL": "B1SOL00P60726xxxx，双目 1360×1360；须核验序列号与分辨率。",
}


@dataclass(frozen=True)
class Reference:
    lower: float
    upper: float
    unit: str
    sample_count: int
    source_label: str
    source_paths: tuple[str, ...]
    status: str
    alert: bool = True

    def __post_init__(self) -> None:
        if self.lower > self.upper or self.sample_count < 1 or not self.source_paths:
            raise ValueError("reference needs ordered bounds and traceable samples")


E1_STEP3_SOURCES = (
    r"C:\Work\E1\Data\eq_18_03\relative_pose\result\strict_cleaned_60s\session\result\step3_quality_report.json",
    r"C:\Work\E1\Data\eq_3\relative_pose\result\selected_60s\session\result\step3_quality_report.json",
)
E1_STEP3_STATUS = "历史 Step3 已通过；n=2；选段/清洗，仅作预警；eq_3 前置 Step2 为旧版"
E1_STEP2_SOURCES = (
    r"C:\Work\E1\Data\eq_18_03\imu\session_19700101_000906\result\imu_evaluation.json",
)
SOL_STEP2_SOURCES = (
    str(HERE.parent / "experiment/results/step2_six_face_validation_20261124/summary.json"),
    str(HERE.parent / "experiment/results/third_party_validation_20261124/step2_external/summary.json"),
)
SOL_STEP3_SOURCES = (
    str(HERE.parent / "experiment/results/step3_efficiency_validation_20261124/summary.json"),
    str(HERE.parent / "experiment/results/third_party_validation_20261124/step3_external_0499/summary.json"),
)


PROFILES: dict[str, dict[tuple[str, str], Reference]] = {
    "E1": {
        ("Step2_IMU", "重力 RMS"): Reference(
            0.0028568154578759025, 0.0028568154578759025, "m/s²", 1,
            "eq_18_03", E1_STEP2_SOURCES,
            "现行六面已通过；n=1；不足以估计正常范围", alert=False),
        ("Step2_IMU", "重力最大残差"): Reference(
            0.012362581119889526, 0.012362581119889526, "m/s²", 1,
            "eq_18_03", E1_STEP2_SOURCES,
            "现行六面已通过；n=1；不足以估计正常范围", alert=False),
        ("Step3_联合", "cam0 Kalibr 重投影 Mean"): Reference(
            0.576847129742, 0.903604701795, "px", 2, "E1 Step3 两台", E1_STEP3_SOURCES,
            E1_STEP3_STATUS),
        ("Step3_联合", "cam1 Kalibr 重投影 Mean"): Reference(
            0.557021037948, 0.872766989436, "px", 2, "E1 Step3 两台", E1_STEP3_SOURCES,
            E1_STEP3_STATUS),
        ("Step3_联合", "Kalibr 陀螺仪残差 Mean"): Reference(
            0.00268984508956, 0.00778691512315, "rad/s", 2,
            "E1 Step3 两台", E1_STEP3_SOURCES,
            E1_STEP3_STATUS),
        ("Step3_联合", "Kalibr 加速度计残差 Mean"): Reference(
            0.0749995004879, 0.16381009266, "m/s²", 2,
            "E1 Step3 两台", E1_STEP3_SOURCES,
            E1_STEP3_STATUS),
        ("Step3_联合", "双相机时间偏移差"): Reference(
            0.00015339630378201352, 0.0001890014346478076, "s", 2,
            "E1 Step3 两台", E1_STEP3_SOURCES,
            E1_STEP3_STATUS),
    },
    "SOL": {
        ("Step2_IMU", "重力 RMS"): Reference(
            0.00013654796631072075, 0.0017678237037510864, "m/s²", 5,
            "0403/0447/0275/0452/0499",
            SOL_STEP2_SOURCES, "现行六面已通过；n=5，仅作预警"),
        ("Step2_IMU", "重力最大残差"): Reference(
            0.0002554713042606238, 0.0030500390535532773, "m/s²", 5,
            "0403/0447/0275/0452/0499",
            SOL_STEP2_SOURCES, "现行六面已通过；n=5，仅作预警"),
        ("Step3_联合", "cam0 Kalibr 重投影 Mean"): Reference(
            0.898127833019, 1.18636651801, "px", 3, "0403/0447/0499",
            SOL_STEP3_SOURCES, "10 fps 已通过；n=3，仅作预警"),
        ("Step3_联合", "cam1 Kalibr 重投影 Mean"): Reference(
            0.8697994691, 1.30521343704, "px", 3, "0403/0447/0499",
            SOL_STEP3_SOURCES, "10 fps 已通过；n=3，仅作预警"),
        ("Step3_联合", "Kalibr 陀螺仪残差 Mean"): Reference(
            0.00540894056411, 0.00702996655202, "rad/s", 3, "0403/0447/0499",
            SOL_STEP3_SOURCES, "10 fps 已通过；n=3，仅作预警"),
        ("Step3_联合", "Kalibr 加速度计残差 Mean"): Reference(
            0.0343297652457, 0.0509581892701, "m/s²", 3, "0403/0447/0499",
            SOL_STEP3_SOURCES, "10 fps 已通过；n=3，仅作预警"),
        ("Step3_联合", "双相机时间偏移差"): Reference(
            0.000023692370628087753, 0.00013608757607887082, "s", 3,
            "0403/0447/0499",
            SOL_STEP3_SOURCES, "10 fps 已通过；n=3，仅作预警"),
    },
}


@dataclass(frozen=True)
class Metric:
    stage: str
    subject: str
    evidence: str
    criterion: str
    kind: str
    bounds: tuple[float, ...] = ()


STEP1_METRICS = (
    Metric("左单目", "平均重投影误差", "mono.cam0.heldout_px.mean",
           "≤0.8 px（留出集）", "max", (0.8,)),
    Metric("左单目", "RMS 重投影误差", "mono.cam0.heldout_px.rms",
           "≤1.0 px（留出集；SOP）", "max", (1,)),
    Metric("左单目", "P95 重投影误差", "mono.cam0.heldout_px.p95",
           "≤2.0 px（留出集）", "max", (2,)),
    Metric("左单目", "留出角点数", "mono.cam0.heldout_px.n",
           "≥500 个，来自独立留出帧", "min", (500,)),
    Metric("右单目", "平均重投影误差", "mono.cam1.heldout_px.mean",
           "≤0.8 px（留出集）", "max", (0.8,)),
    Metric("右单目", "RMS 重投影误差", "mono.cam1.heldout_px.rms",
           "≤1.0 px（留出集；SOP）", "max", (1,)),
    Metric("右单目", "P95 重投影误差", "mono.cam1.heldout_px.p95",
           "≤2.0 px（留出集）", "max", (2,)),
    Metric("右单目", "留出角点数", "mono.cam1.heldout_px.n",
           "≥500 个，来自独立留出帧", "min", (500,)),
    Metric("左投右", "平均重投影误差",
           "stereo.heldout_cross_projection.cam0_pose_to_cam1_px.mean",
           "≤1.0 px（留出集）", "max", (1,)),
    Metric("左投右", "RMS 重投影误差",
           "stereo.heldout_cross_projection.cam0_pose_to_cam1_px.rms",
           "≤1.5 px（留出集；SOP）", "max", (1.5,)),
    Metric("左投右", "P95 重投影误差",
           "stereo.heldout_cross_projection.cam0_pose_to_cam1_px.p95",
           "≤2.5 px（留出集）", "max", (2.5,)),
    Metric("左投右", "留出角点数",
           "stereo.heldout_cross_projection.cam0_pose_to_cam1_px.n",
           "≥500 个，来自独立留出帧", "min", (500,)),
    Metric("右投左", "平均重投影误差",
           "stereo.heldout_cross_projection.cam1_pose_to_cam0_px.mean",
           "≤1.0 px（留出集）", "max", (1,)),
    Metric("右投左", "RMS 重投影误差",
           "stereo.heldout_cross_projection.cam1_pose_to_cam0_px.rms",
           "≤1.5 px（留出集；SOP）", "max", (1.5,)),
    Metric("右投左", "P95 重投影误差",
           "stereo.heldout_cross_projection.cam1_pose_to_cam0_px.p95",
           "≤2.5 px（留出集）", "max", (2.5,)),
    Metric("右投左", "留出角点数",
           "stereo.heldout_cross_projection.cam1_pose_to_cam0_px.n",
           "≥500 个，来自独立留出帧", "min", (500,)),
    Metric("训练", "双目训练帧对", "stereo.training_pairs", "≥20 对", "min", (20,)),
    Metric("训练", "双目留出帧对", "stereo.heldout_pairs", "≥10 对", "min", (10,)),
    Metric("训练", "cam0 训练视图", "mono.cam0.training_views", "≥20 个", "min", (20,)),
    Metric("训练", "cam1 训练视图", "mono.cam1.training_views", "≥20 个", "min", (20,)),
    Metric("训练", "cam0 训练 RMS", "mono.cam0.training_rms_px", "≤1.0 px", "max", (1,)),
    Metric("训练", "cam1 训练 RMS", "mono.cam1.training_rms_px", "≤1.0 px", "max", (1,)),
    Metric("过程", "训练/留出隔离", "heldout_evaluation.selection；帧索引",
           "训练和留出帧不重合；留出点不按误差筛除", "yes"),
    Metric("覆盖", "外缘留出角点数", "_audit_outer70_min_n",
           "四方向各≥100 个；r≥画面半对角线的70%", "min", (100,)),
    Metric("覆盖", "外缘方位与帧数", "留出角点分布图；留出帧索引",
           "四方向外缘各象限≥20 点，来自≥5 个独立帧", "yes"),
    Metric("输入", "设备与板参数", "manifest.json；camera.yaml: board",
           "序列号一致；板尺寸与实物核对，误差≤0.5 mm", "yes"),
    Metric("模型", "镜头与双目模型", "camera.yaml: camera / stereo",
           "投影模型与镜头一致；分辨率正确；双目变换为有效刚体", "yes"),
    Metric("交付", "Step1 文件", "camera.yaml；camera_evaluation.json",
           "参数及评估文件齐全，且与设备序列号对应", "yes"),
)

STEP1_GROUPS = (
    ("左单目｜左相机自投影", "左单目"),
    ("右单目｜右相机自投影", "右单目"),
    ("左投右｜左相机位姿投到右图", "左投右"),
    ("右投左｜右相机位姿投到左图", "右投左"),
)

STEP2_METRICS = (
    Metric("静止", "有效静止状态", "static.has_static",
           "至少一段连续稳定静止，采集期间无碰撞/饱和", "yes"),
    Metric("静止", "累计静止时长", "static.seconds", "≥60 s", "min", (60,)),
    Metric("静止", "静止窗口数", "static.windows", "≥6 段", "min", (6,)),
    Metric("静止诊断", "最安静角速度", "static.quietest_gyro_rad_s",
           "≤0.01 rad/s", "max", (0.01,)),
    Metric("静止诊断", "最安静加速度波动", "static.quietest_accel_spread",
           "≤0.02 m/s²", "max", (0.02,)),
    Metric("静止诊断", "陀螺 X 轴静止 RMS", "static.gyro_rms_rad_s[0]",
           "≤0.01 rad/s", "max", (0.01,)),
    Metric("静止诊断", "陀螺 Y 轴静止 RMS", "static.gyro_rms_rad_s[1]",
           "≤0.01 rad/s", "max", (0.01,)),
    Metric("静止诊断", "陀螺 Z 轴静止 RMS", "static.gyro_rms_rad_s[2]",
           "≤0.01 rad/s", "max", (0.01,)),
    Metric("六面", "姿态覆盖", "accelerometer_static_cleanup.pose_clusters",
           "恰有 6 个姿态簇", "eq", (6,)),
    Metric("六面", "缺失面", "accelerometer_static_cleanup.missing_faces",
           "六个方向无缺面", "yes"),
    Metric("六面", "六轴方向核对", "六面代表加速度向量",
           "每面代表向量距对应轴≤30°", "yes"),
    *(Metric("六面", f"姿态簇 {index + 1} 有效窗口",
             f"len(accelerometer_static_cleanup.clusters[{index}].accepted_window_indices)",
             "≥1 段", "min", (1,)) for index in range(6)),
    Metric("窗口", "保留窗口数", "accelerometer_static_cleanup.retained_windows",
           "≥6 段，覆盖六面", "min", (6,)),
    Metric("窗口", "窗口剔除率", "removed_windows / all_windows",
           "≤20%", "max", (0.2,)),
    Metric("拟合", "设计矩阵秩", "accelerometer_fit.design_rank", "≥6", "min", (6,)),
    Metric("拟合", "设计条件数", "accelerometer_fit.design_condition",
           "≤100", "max", (100,)),
    Metric("拟合", "质量评价窗口数", "accelerometer_fit.quality_evaluation_windows",
           "≥6 段", "min", (6,)),
    Metric("拟合", "质量窗口一致性", "质量评价窗口索引与保留窗口索引",
           "两者完全一致，剔除原因有记录", "yes"),
    Metric("质量", "重力 RMS", "accelerometer_fit.gravity_rms_m_s2",
           "≤0.01 m/s²（保留窗口）", "max", (0.01,)),
    Metric("质量", "重力最大残差", "accelerometer_fit.gravity_max_m_s2",
           "≤0.03 m/s²（保留窗口）", "max", (0.03,)),
    Metric("参数", "陀螺偏置", "imu.yaml: gyroscope.bias_rad_s",
           "三轴有限，静止复测去偏均值模长≤0.01 rad/s", "yes"),
    Metric("参数", "加速度偏置与矩阵", "imu.yaml: accelerometer.bias_m_s2 / correction_matrix",
           "偏置有限；矩阵行列式>0，三轴尺度0.95–1.05", "yes"),
    Metric("Allan", "陀螺噪声密度", "allan.gyro.noise_density",
           "≤0.001 rad/s/√Hz", "max", (0.001,)),
    Metric("Allan", "加速度噪声密度", "allan.accel.noise_density",
           "≤0.01 m/s²/√Hz", "max", (0.01,)),
    Metric("独立复测", "复测六面覆盖", "未参与拟合的六面静止数据",
           "独立数据覆盖 +X/-X/+Y/-Y/+Z/-Z", "yes"),
    Metric("独立复测", "复测重力 RMS", "未参与拟合的六面静止数据",
           "≤0.03 m/s²", "max", (0.03,)),
    Metric("独立复测", "复测陀螺均值模长", "未参与拟合的静止数据",
           "≤0.01 rad/s", "max", (0.01,)),
)

STEP3_METRICS = (
    Metric("内部拟合质量", "cam0 Kalibr 重投影 Mean", "checks.cam0_reprojection_mean_px.value",
           "≤1.5 px", "max", (1.5,)),
    Metric("内部拟合质量", "cam1 Kalibr 重投影 Mean", "checks.cam1_reprojection_mean_px.value",
           "≤1.5 px", "max", (1.5,)),
    Metric("内部拟合质量", "Kalibr 陀螺仪残差 Mean", "checks.gyroscope_mean_rad_s.value",
           "≤0.012 rad/s", "max", (0.012,)),
    Metric("内部拟合质量", "Kalibr 加速度计残差 Mean", "checks.accelerometer_mean_m_s2.value",
           "≤0.18 m/s²", "max", (0.18,)),
    Metric("同步", "双相机时间偏移差", "camera_timeshift_delta_s",
           "≤0.001 s（1 ms）", "max", (0.001,)),
    Metric("内部拟合诊断", "cam0 重投影 Median", "residuals[cam0 reprojection].median",
           "≤1.2 px", "max", (1.2,)),
    Metric("内部拟合诊断", "cam0 重投影 Std", "residuals[cam0 reprojection].std",
           "≤2.0 px", "max", (2,)),
    Metric("内部拟合诊断", "cam1 重投影 Median", "residuals[cam1 reprojection].median",
           "≤1.2 px", "max", (1.2,)),
    Metric("内部拟合诊断", "cam1 重投影 Std", "residuals[cam1 reprojection].std",
           "≤2.0 px", "max", (2,)),
    Metric("内部拟合诊断", "陀螺残差 Median", "residuals[imu0 gyroscope].median",
           "≤0.01 rad/s", "max", (0.01,)),
    Metric("内部拟合诊断", "陀螺残差 Std", "residuals[imu0 gyroscope].std",
           "≤0.03 rad/s", "max", (0.03,)),
    Metric("内部拟合诊断", "加速度残差 Median", "residuals[imu0 accelerometer].median",
           "≤0.12 m/s²", "max", (0.12,)),
    Metric("内部拟合诊断", "加速度残差 Std", "residuals[imu0 accelerometer].std",
           "≤0.25 m/s²", "max", (0.25,)),
    Metric("结构", "锁定相机内参", "云端 camchain；Step1 camera.yaml",
           "模型、分辨率、K/D 与 Step1 完全一致", "yes"),
    Metric("结构", "锁定双目外参", "云端 T_cam1_cam0；Step1 stereo.T_cam1_cam0",
           "双目 R/T 沿用 Step1，未重新求解", "yes"),
    Metric("结构", "T_cam_imu 一致性", "云端 cam0/cam1.T_cam_imu",
           "均为有效刚体；双目链旋转闭合≤0.2°、平移≤2 mm", "yes"),
    Metric("同步", "cam0 绝对时间偏移", "cloud cam0.timeshift_cam_imu",
           "绝对值≤0.05 s（50 ms）", "absmax", (0.05,)),
    Metric("同步", "cam1 绝对时间偏移", "cloud cam1.timeshift_cam_imu",
           "绝对值≤0.05 s（50 ms）", "absmax", (0.05,)),
    Metric("前置", "Step1/2 放行", "camera_evaluation.json；imu_evaluation.json",
           "Step1 与 Step2 均按本表人工审核条件合格", "yes"),
    Metric("输入", "动态时序与设备", "三路时间戳；设备标识；相机分辨率",
           "同设备、三路重叠≥60 s、三轴激励且无饱和", "yes"),
    Metric("交付", "最终参数发布", "calibration.yaml；step3_quality_report.json",
           "候选参数及报告齐全、与设备号对应；审核后发布", "yes"),
    Metric("重复求解", "相机-IMU 旋转差", "重复求解 T_cam_imu 对比",
           "两段独立动态数据求解差≤1°", "max", (1,)),
    Metric("重复求解", "相机-IMU 平移差", "重复求解 T_cam_imu 对比",
           "两段独立动态数据求解差≤10 mm", "max", (10,)),
    Metric("外部精度", "参考真值独立性", "独立真值 / 参考系统",
           "参考系统未使用本次拟合数据", "yes"),
    Metric("外部精度", "独立验证旋转误差", "独立真值 / 参考系统",
           "与独立真值差≤1°", "max", (1,)),
    Metric("外部精度", "独立验证平移误差", "独立真值 / 参考系统",
           "与独立真值差≤10 mm", "max", (10,)),
)

def _outward(value: float, *, upper: bool) -> Decimal:
    number = Decimal(str(value))
    quantum = Decimal(1).scaleb(number.adjusted() - 11)
    return number.quantize(quantum,
                           rounding=ROUND_CEILING if upper else ROUND_FLOOR)


def _reference_formula(row: int, reference: Reference) -> str:
    if not reference.alert:
        return "仅观察"
    upper = _outward(reference.upper, upper=True)
    return (f'=IF(E{row}="","待填",'
            f'IF(AND(ISNUMBER(E{row}),E{row}<={upper}),'
            '"不高于上界","高于观察上界"))')


def load_step1_report(path: Path | None, device: str) -> dict | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"{device} Step1 report does not exist: {path}")
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    size = tuple(report.get("image_size") or ())
    if size != IMAGE_SIZE[device]:
        raise ValueError(f"{device} Step1 image_size {size} differs from {IMAGE_SIZE[device]}")
    method = (report.get("training_policy") or {}).get("inverse_projection_method") or ""
    if "900x900" not in method:
        raise ValueError(f"{device} Step1 report is not the current 900x900 full-board method")
    heldout = report.get("heldout_evaluation") or {}
    rows = heldout.get("radial_image_center_10px")
    if not isinstance(rows, list):
        raise ValueError(f"{device} Step1 report lacks radial_image_center_10px; old radial_10px is incompatible")
    origin = heldout.get("radial_image_center_origin_px")
    expected = [size[0] / 2, size[1] / 2]
    if not isinstance(origin, list) or len(origin) != 2 or any(
        not math.isclose(float(actual), target, abs_tol=1e-6)
        for actual, target in zip(origin, expected)
    ):
        raise ValueError(f"{device} Step1 radial origin is not image geometric center {expected}")
    present = set()
    seen = set()
    radial_totals = defaultdict(lambda: [0, 0.0])
    outer_counts = defaultdict(int)
    outer_start = 0.7 * math.hypot(size[0] / 2, size[1] / 2)
    for row in rows:
        metric = row.get("metric")
        start = int(row.get("radius_start_px", -1))
        end = int(row.get("radius_end_px", -1))
        count = int(row.get("corners", 0))
        mean = float(row.get("mean_error_px", float("nan")))
        if (metric not in RADIAL_METRICS or start < 0 or start % 10 or end != start + 10
                or count <= 0 or not math.isfinite(mean) or mean < 0
                or (metric, start) in seen):
            raise ValueError(f"invalid radial_image_center_10px row: {row}")
        seen.add((metric, start))
        present.add(metric)
        radial_totals[metric][0] += count
        radial_totals[metric][1] += count * mean
        if start >= outer_start:
            outer_counts[metric] += count
    if present != set(RADIAL_METRICS):
        raise ValueError(f"{device} Step1 radial report lacks a metric: {set(RADIAL_METRICS) - present}")
    for metric in RADIAL_METRICS:
        overall = heldout["metrics"][metric]
        count, error_sum = radial_totals[metric]
        if count != overall["n"] or not math.isclose(
            error_sum / count, overall["mean"], rel_tol=1e-6, abs_tol=1e-6
        ):
            raise ValueError(f"{device} radial and overall held-out values differ for {metric}")
    report["_audit_outer70_min_n"] = min(outer_counts[metric] for metric in RADIAL_METRICS)
    report["_source_path"] = str(path.resolve())
    return report


def _step1_prefill(report: dict | None) -> dict[str, object]:
    if report is None:
        return {}
    values = {}
    for metric in STEP1_METRICS:
        if metric.kind == "yes":
            continue
        value = report
        for key in metric.evidence.split("."):
            if not isinstance(value, dict) or key not in value:
                break
            value = value[key]
        else:
            if isinstance(value, (int, float)):
                values[metric.evidence] = value
    return values


def _metric_formula(row: int, metric: Metric) -> str:
    cell = f"E{row}"
    if metric.kind in ("diag", "text"):
        return f'=IF({cell}="","待填","仅记录")'
    if metric.kind == "required_diag":
        return (f'=IF({cell}="","待审核",'
                f'IF(AND(ISNUMBER({cell}),{cell}>=0),"仅记录","不合格"))')
    if metric.kind == "yes":
        condition = f'{cell}="是"'
    else:
        values = [f"{value:.12g}" for value in metric.bounds]
        if metric.kind == "max":
            condition = f"AND(ISNUMBER({cell}),{cell}>=0,{cell}<={values[0]})"
        elif metric.kind == "min":
            condition = f"AND(ISNUMBER({cell}),{cell}>={values[0]})"
        elif metric.kind == "eq":
            condition = f"AND(ISNUMBER({cell}),{cell}={values[0]})"
        elif metric.kind == "range":
            condition = f"AND(ISNUMBER({cell}),{cell}>={values[0]},{cell}<={values[1]})"
        elif metric.kind == "absmax":
            condition = f"AND(ISNUMBER({cell}),ABS({cell})<={values[0]})"
        else:
            raise ValueError(f"unknown metric kind: {metric.kind}")
    return f'=IF({cell}="","待审核",IF({condition},"合格","不合格"))'


def _fill_reference(ws, row: int, device: str, metric: Metric,
                    report: dict | None) -> None:
    target = ws.cell(row, 8)
    indicator = ws.cell(row, 9)
    reference = PROFILES[device].get((ws.title, metric.subject))
    example = _step1_prefill(report) if ws.title == "Step1_双目" else {}
    if metric.evidence in example:
        value = example[metric.evidence]
        unit = ("px" if metric.evidence.endswith((".mean", ".rms", ".p95"))
                or "RMS" in metric.subject else
                "角点" if "角点" in metric.subject else
                "帧对" if "帧对" in metric.subject else
                "视图" if "视图" in metric.subject else "")
        target.value = f"现行整板单次示例 {value!r} {unit}；n=1 次标定，不估计正常范围"
        target.comment = Comment(f"当前示例录制来源：\n{report['_source_path']}", "DataProcess")
        indicator.value = "仅观察"
    elif ws.title == "Step1_双目" and metric.kind not in ("yes", "diag", "text"):
        target.value = "现行整板示例报告待提供"
        indicator.value = "参考不足"
    elif reference is not None:
        value_text = (f"观测值 {reference.lower!r} {reference.unit}"
                      if reference.sample_count == 1 else
                      f"{_outward(reference.lower, upper=False)}–"
                      f"{_outward(reference.upper, upper=True)} {reference.unit}")
        target.value = f"{value_text}\n{reference.status}；{reference.source_label}"
        target.comment = Comment(
            f"原始极值：{reference.lower!r}–{reference.upper!r} {reference.unit}\n"
            "样本来源：\n" + "\n".join(reference.source_paths), "DataProcess")
        indicator.value = _reference_formula(row, reference)
    else:
        target.value = "—"
        indicator.value = "不适用"
    for cell in (target, indicator):
        cell.font = Font(name="Microsoft YaHei", size=10, color="20313D")
        cell.alignment = Alignment(vertical="center", wrap_text=True,
                                   horizontal="center" if cell == indicator else "left")
        cell.fill = PatternFill("solid", fgColor="FFF4D6" if cell == indicator else "F7FAFA")
    if len(str(target.value)) > 45:
        ws.row_dimensions[row].height = max(ws.row_dimensions[row].height or 0, 70)


def _sheet_header(ws, device: str, title: str, note: str, color: str,
                  *, metric_header: bool = True) -> None:
    ws.sheet_properties.tabColor = color
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    widths = {"A": 10, "B": 17, "C": 28, "D": 43, "E": 18,
              "F": 13, "G": 27, "H": 47, "I": 18}
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    ws.merge_cells("A1:I1")
    ws["A1"] = f"{device}｜{title}"
    ws["A1"].font = Font(name="Microsoft YaHei", size=17, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="20313D")
    ws["A1"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[1].height = 38
    ws.merge_cells("A2:I2")
    ws["A2"] = PROFILE_CONTEXT[device]
    ws["A2"].font = Font(name="Microsoft YaHei", size=10, color="FFFFFF")
    ws["A2"].fill = PatternFill("solid", fgColor=color)
    ws["A2"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[2].height = 27
    ws.merge_cells("A3:I3")
    ws["A3"] = note
    ws["A3"].font = Font(name="Microsoft YaHei", size=10, color="576B74")
    ws["A3"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[3].height = 27
    for address, label in (("A4", "设备标识"), ("D4", "审核人"),
                           ("G4", "正式结论"), ("G6", "样本观察预警"),
                           ("A5", "录制 / 结果目录"), ("G5", "审核日期"),
                           ("A6", "证据目录")):
        cell = ws[address]
        cell.value = label
        cell.font = Font(name="Microsoft YaHei", size=10, bold=True, color="20313D")
        cell.fill = PatternFill("solid", fgColor="F3F7F8")
        cell.alignment = Alignment(vertical="center", horizontal="center")
    for area in ("B4:C4", "E4:F4", "H4:I4", "B5:F5", "H5:I5",
                 "B6:F6", "H6:I6"):
        ws.merge_cells(area)
    for address in ("B4", "E4", "B5", "H5", "B6"):
        ws[address].fill = PatternFill("solid", fgColor="FFF4D6")
        ws[address].font = Font(name="Microsoft YaHei", size=10, color="20313D")
        ws[address].alignment = Alignment(vertical="center", indent=1)
    ws["H5"].number_format = "yyyy-mm-dd"
    for row in (4, 5):
        ws.row_dimensions[row].height = 27
    ws.row_dimensions[6].height = 34
    ws.merge_cells("A7:I7")
    ws["A7"] = ("本表采用现行 SOP 与暂行工程放行线；H 列样本仅供对照，"
                "I 列预警不替代放行判定。")
    ws["A7"].font = Font(name="Microsoft YaHei", size=10, color="20313D")
    ws["A7"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[7].height = 25
    ws.merge_cells("A8:I8")
    ws["A8"] = ("E 列填写待审核值；人工检查项填“是”或“否”；"
                "F 列自动判定，H 列为设备样本参考。")
    ws["A8"].font = Font(name="Microsoft YaHei", size=10, bold=True, color="20313D")
    ws["A8"].fill = PatternFill("solid", fgColor="E7F2F2")
    ws["A8"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[8].height = 26
    if metric_header:
        _metric_header(ws, 9)


def _metric_header(ws, row: int) -> None:
    headers = ("序号", "阶段 / 指标组", "评价指标", "通用放行条件",
               "待审核值", "判定", "证据 / 备注", "当前示例 / 样本参考", "样本预警")
    for column, title in enumerate(headers, 1):
        cell = ws.cell(row, column, title)
        cell.font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="20313D")
        cell.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
    ws.row_dimensions[row].height = 32


def _metric_rows(ws, device: str, metrics: tuple[Metric, ...], report: dict | None,
                 start: int, sequence_offset: int = 0) -> int:
    yes_validation = DataValidation(type="list", formula1='"是,否"', allow_blank=True)
    number_validation = DataValidation(type="decimal", operator="between",
                                       formula1="-1000000000000", formula2="1000000000000",
                                       allow_blank=True)
    percent_validation = DataValidation(type="decimal", operator="between",
                                        formula1="0", formula2="1", allow_blank=True)
    yes_validation.showErrorMessage = True
    number_validation.showErrorMessage = True
    percent_validation.showErrorMessage = True
    ws.add_data_validation(yes_validation)
    ws.add_data_validation(number_validation)
    ws.add_data_validation(percent_validation)
    edge = Border(bottom=Side(style="hair", color="D7E1E5"))
    for index, metric in enumerate(metrics, 1):
        row = start + index - 1
        values = (sequence_offset + index, metric.stage, metric.subject,
                  metric.criterion, None, _metric_formula(row, metric), None)
        for column, value in enumerate(values, 1):
            cell = ws.cell(row, column, value)
            cell.font = Font(name="Microsoft YaHei", size=10, color="20313D",
                             bold=column == 3)
            cell.alignment = Alignment(vertical="center", wrap_text=True,
                                       horizontal="center" if column in (1, 2, 5, 6) else "left")
            cell.border = edge
            if index % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="F7FAFA")
        ws.cell(row, 5).fill = PatternFill("solid", fgColor="FFF4D6")
        ws.cell(row, 7).fill = PatternFill("solid", fgColor="F8FBFA")
        ws.row_dimensions[row].height = 48 if len(metric.criterion) > 38 else 38
        _fill_reference(ws, row, device, metric, report)
        if metric.kind == "yes":
            yes_validation.add(ws.cell(row, 5))
        elif metric.subject == "窗口剔除率":
            ws.cell(row, 5).number_format = "0.0%"
            percent_validation.add(ws.cell(row, 5))
        elif metric.kind not in ("text",):
            number_validation.add(ws.cell(row, 5))
    return start + len(metrics) - 1


def _finish_summary(ws, last: int, filter_last: int | None) -> None:
    ws["H4"] = (f'=IF(COUNTIF(F10:F{last},"不合格")>0,"不合格",'
                f'IF(OR(B4="",E4="",B5="",H5="",'
                f'COUNTIF(F10:F{last},"待审核")>0),"待审核","合格"))')
    ws["H4"].font = Font(name="Microsoft YaHei", size=11, bold=True, color="20313D")
    ws["H4"].fill = PatternFill("solid", fgColor="FFF4D6")
    ws["H4"].alignment = Alignment(vertical="center", horizontal="center")
    ws["H6"] = (f'=IF(COUNTIF(I10:I{last},"高于观察上界")>0,'
                f'COUNTIF(I10:I{last},"高于观察上界")&" 项需复核",'
                f'IF(COUNTIF(I10:I{last},"待填")>0,"待填",'
                f'IF(COUNTIF(I10:I{last},"不高于上界")>0,"0 项","参考不足")))')
    ws["H6"].font = Font(name="Microsoft YaHei", size=10, bold=True, color="20313D")
    ws["H6"].fill = PatternFill("solid", fgColor="FFF4D6")
    ws["H6"].alignment = Alignment(vertical="center", horizontal="center")
    for value, fill, color in (("合格", "E5F4EA", "287D59"),
                               ("不合格", "FCE9E7", "B54343"),
                               ("待审核", "FFF2D8", "B8751A")):
        ws.conditional_formatting.add(
            f"F10:F{last}", FormulaRule(formula=[f'F10="{value}"'],
                                        fill=PatternFill("solid", fgColor=fill),
                                        font=Font(name="Microsoft YaHei", bold=True, color=color)))
    for value, fill, color in (("不高于上界", "E5F4EA", "287D59"),
                               ("高于观察上界", "FFF2D8", "B8751A"),
                               ("参考不足", "F3F7F8", "576B74")):
        ws.conditional_formatting.add(
            f"I10:I{last}", FormulaRule(formula=[f'I10="{value}"'],
                                        fill=PatternFill("solid", fgColor=fill),
                                        font=Font(name="Microsoft YaHei", bold=True, color=color)))
    if filter_last is not None:
        ws.auto_filter.ref = f"A9:I{filter_last}"


def _section(ws, row: int, title: str, description: str = "") -> int:
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=9)
    cell = ws.cell(row, 1, title)
    cell.fill = PatternFill("solid", fgColor="126E77")
    cell.font = Font(name="Microsoft YaHei", size=11, bold=True, color="FFFFFF")
    cell.alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[row].height = 28
    if description:
        ws.merge_cells(start_row=row + 1, start_column=1,
                       end_row=row + 1, end_column=9)
        cell = ws.cell(row + 1, 1, description)
        cell.font = Font(name="Microsoft YaHei", size=10, color="576B74")
        cell.alignment = Alignment(vertical="center", indent=1)
        ws.row_dimensions[row + 1].height = 25
        return row + 2
    return row + 1


def _radial_bands(report: dict | None, device: str, width: int) -> list[dict]:
    size = IMAGE_SIZE[device]
    maximum = math.hypot(size[0] / 2, size[1] / 2)
    count = math.ceil(maximum / width)
    grouped = defaultdict(lambda: [0.0, 0])
    if report is not None:
        rows = report["heldout_evaluation"]["radial_image_center_10px"]
        for row in rows:
            metric = row["metric"]
            start = int(row["radius_start_px"])
            band = start // width
            if band >= count:
                raise ValueError(f"radial bin {start} exceeds frame-corner radius")
            corners = int(row["corners"])
            slot = grouped[(metric, band)]
            slot[0] += float(row["mean_error_px"]) * corners
            slot[1] += corners
    result = []
    for index in range(count):
        metrics = {}
        for metric in RADIAL_METRICS:
            total, corners = grouped[(metric, index)]
            metrics[metric] = (None if corners == 0 else total / corners,
                               None if report is None else corners)
        result.append({"start": index * width, "metrics": metrics})
    return result


def _step1_radial_summary(ws, device: str, report: dict | None,
                          last: int) -> int:
    start = _section(
        ws, last + 2, "现行单次示例｜画面中心径向误差示意图",
        "四条曲线为留出角点的 50 px 分带平均误差；半径从各目标图像中心起算。"
        "空白处无角点；外缘覆盖放行见下方指标。")
    if report is not None:
        ws.cell(start - 1, 1).comment = Comment(
            "现行 Step1 报告：\n" + report["_source_path"] +
            "\n字段：heldout_evaluation.radial_image_center_10px",
            "DataProcess")
    if report is None:
        ws.cell(start, 1, "现行 Step1 报告待提供")
        return start + 2

    headings = ("画面中心半径 px", "左单目", "右单目", "左投右（右图）", "右投左（左图）")
    for column, heading in enumerate(headings, 12):
        ws.cell(1, column, heading)
    bands = _radial_bands(report, device, 50)
    for index, band in enumerate(bands, 2):
        ws.cell(index, 12, band["start"])
        for metric_index, metric in enumerate(RADIAL_METRICS, 13):
            ws.cell(index, metric_index, band["metrics"][metric][0])
    for column in "LMNOP":
        ws.column_dimensions[column].hidden = True

    chart = ScatterChart()
    chart.title = "留出角点径向平均重投影误差"
    chart.x_axis.title = "距画面中心半径 (px)"
    chart.y_axis.title = "平均误差 (px)"
    chart.x_axis.scaling.min = 0
    chart.x_axis.scaling.max = math.ceil(
        math.hypot(IMAGE_SIZE[device][0] / 2, IMAGE_SIZE[device][1] / 2) / 50
    ) * 50
    chart.x_axis.majorUnit = 200
    chart.y_axis.scaling.min = 0
    chart.scatterStyle = "lineMarker"
    chart.width = 24
    chart.height = 10
    chart.display_blanks = "gap"
    chart.visible_cells_only = False
    chart.legend.position = "b"
    x_values = ChartReference(ws, min_col=12, min_row=2, max_row=len(bands) + 1)
    for column, title, color in ((13, "左单目", "126E77"),
                                 (14, "右单目", "B8751A"),
                                 (15, "左投右（右图半径）", "327DAD"),
                                 (16, "右投左（左图半径）", "B54343")):
        y_values = ChartReference(ws, min_col=column, min_row=2,
                                  max_row=len(bands) + 1)
        series = Series(y_values, x_values, title=title)
        series.graphicalProperties.line.solidFill = color
        series.marker.symbol = "circle"
        series.marker.size = 4
        series.marker.graphicalProperties.solidFill = color
        series.marker.graphicalProperties.line.solidFill = color
        chart.series.append(series)
    ws.add_chart(chart, f"A{start}")
    return start + 22


def _other_extra(ws, last: int) -> int:
    if ws.title == "Step2_IMU":
        return _section(
            ws, last + 2, "指标口径",
            "重力拟合残差取自保留窗口；独立复测须使用未参与拟合的数据。"
            "随机游走需≥30 min 静置单独评估，短时上界不用于放行。")
    return _section(
        ws, last + 2, "指标口径",
        "Kalibr Mean/Median/Std 为内部拟合残差；重复求解检验稳定性。"
        "旋转/平移准确度须由独立真值检验，缺数据不得填写合格。")


def build(device: str, output: Path, step1_report: Path | None = None) -> None:
    if device not in PROFILES:
        raise ValueError(f"unknown device: {device}")
    report = load_step1_report(step1_report, device)
    workbook = Workbook()
    workbook.remove(workbook.active)
    workbook.calculation = CalcProperties(calcMode="auto", fullCalcOnLoad=True)
    configurations = (
        ("Step1_双目", "Step1 双目相机", "126E77",
         "四方向留出误差、样本数与外缘覆盖分别放行；径向图只展示距离分布。",
         STEP1_METRICS),
        ("Step2_IMU", "Step2 静态 IMU", "287D59",
         "依次核对静止、六面、拟合、噪声与独立复测。", STEP2_METRICS),
        ("Step3_联合", "Step3 相机-IMU 联合", "B8751A",
         "内部拟合、同步、位姿链和独立真值分别审核。", STEP3_METRICS),
    )
    for name, title, color, note, metrics in configurations:
        ws = workbook.create_sheet(name)
        _sheet_header(ws, device, title, note, color,
                      metric_header=name != "Step1_双目")
        if name == "Step1_双目":
            primary = metrics[:16]
            row = 9
            for index, (group_title, stage) in enumerate(STEP1_GROUPS):
                header = _section(ws, row, group_title)
                _metric_header(ws, header)
                group_metrics = tuple(metric for metric in primary if metric.stage == stage)
                primary_last = _metric_rows(ws, device, group_metrics, report,
                                            header + 1, sequence_offset=index * 4)
                row = primary_last + 2
            secondary_start = _step1_radial_summary(ws, device, report, primary_last)
            secondary_header = _section(ws, secondary_start,
                                        "训练、覆盖与输入检查")
            _metric_header(ws, secondary_header)
            secondary_last = _metric_rows(
                ws, device, metrics[16:], report, secondary_header + 1,
                sequence_offset=len(primary))
            _finish_summary(ws, secondary_last, None)
            final = secondary_last
        else:
            last = _metric_rows(ws, device, metrics, None, 10)
            _finish_summary(ws, last, last)
            final = _other_extra(ws, last)
        ws.print_title_rows = "1:8" if name == "Step1_双目" else "1:9"
        ws.print_area = f"A1:I{final}"
        ws.page_setup.orientation = "landscape"
        ws.page_setup.paperSize = ws.PAPERSIZE_A3
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.oddFooter.center.text = "第 &P 页 / 共 &N 页"
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=tuple(PROFILES), help="Build only one device")
    parser.add_argument("--output", type=Path, help="Output path for --device")
    parser.add_argument("--e1-step1-report", type=Path,
                        help="Current E1 900x900 Step1 camera_evaluation.json")
    parser.add_argument("--sol-step1-report", type=Path,
                        help="Current SOL 900x900 Step1 camera_evaluation.json")
    args = parser.parse_args()
    if args.output is not None and args.device is None:
        parser.error("--output requires --device")
    devices = (args.device,) if args.device else tuple(PROFILES)
    for device in devices:
        output = args.output or HERE / f"当前三步标定审核表_{device}_通用放行_20261125.xlsx"
        requested = args.e1_step1_report if device == "E1" else args.sol_step1_report
        default = HERE.parent / "experiment/results/device_review_baselines_20261125" / device / "camera_evaluation.json"
        report = requested if requested is not None else (default if default.is_file() else None)
        build(device, output, report)
        print(output.resolve())


if __name__ == "__main__":
    main()

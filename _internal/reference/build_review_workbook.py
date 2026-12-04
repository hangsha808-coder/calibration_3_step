"""Build the three-step calibration review workbook."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.workbook.properties import CalcProperties


DEFAULT_OUTPUT = Path(__file__).with_name("当前三步标定审核表_20261125.xlsx")


@dataclass(frozen=True)
class Check:
    category: str
    subject: str
    evidence: str
    criterion: str
    kind: str
    bounds: tuple[float, ...] = ()


STEP1 = [
    Check("输入", "设备身份", "各录制组 manifest.json / camera.yaml: device_serial",
          "同一批次各组及输出属于同一设备；缺序列号时记录人工核验依据", "yes"),
    Check("输入", "标定板配置", "camera.yaml: board；实物板参数",
          "行列数、Tag 尺寸/间距、家族和方向与实物一致", "yes"),
    Check("输入", "左右影像分辨率", "camera.yaml: camera.cam0/cam1.resolution；原始视频",
          "同组左右一致，且两目输出均与原始视频一致", "yes"),
    Check("模型", "相机模型", "camera.yaml: camera.cam0/cam1",
          "两目均为 pinhole + equidistant，且各有 4 个 KB4 系数", "yes"),
    Check("过程", "主抽帧步长", "camera_evaluation.json: sample_stride",
          "等于 12 帧/次", "eq", (12,)),
    Check("过程", "不足量补采", "camera_evaluation.json: training_policy.sampling",
          "任一平衡训练容量不足 120 时包含 stride 7；否则仅 stride 12", "yes"),
    Check("过程", "训练/留出隔离", "camera_evaluation.json: heldout_evaluation.selection；帧索引",
          "留出时间段未参与训练；留出角点集合不受最终模型误差影响", "yes"),
    Check("过程", "多组平衡", "camera_evaluation.json: mono.*.group_balance / stereo.group_balance",
          "group_balance.selected_by_session 每组至少 1；抽样配额最大差不超过 1", "yes"),
    Check("训练", "cam0 训练视图", "camera_evaluation.json: mono.cam0.training_views",
          "20 至 120 个（含边界）", "range", (20, 120)),
    Check("训练", "cam1 训练视图", "camera_evaluation.json: mono.cam1.training_views",
          "20 至 120 个（含边界）", "range", (20, 120)),
    Check("训练", "cam0 训练 RMS", "camera_evaluation.json: mono.cam0.training_rms_px",
          "不超过 5 px", "max", (5,)),
    Check("训练", "cam1 训练 RMS", "camera_evaluation.json: mono.cam1.training_rms_px",
          "不超过 5 px", "max", (5,)),
    Check("训练", "双目训练帧对", "camera_evaluation.json: stereo.training_pairs",
          "12 至 120 对（含边界）", "range", (12, 120)),
    Check("留出", "双目留出帧对", "camera_evaluation.json: stereo.heldout_pairs",
          "至少 3 对", "min", (3,)),
    Check("留出", "cam0 自投影角点", "camera_evaluation.json: mono.cam0.heldout_px.n",
          "至少 64 个", "min", (64,)),
    Check("留出", "cam0 留出自投影 RMS", "camera_evaluation.json: mono.cam0.heldout_px.rms",
          "不超过 3 px", "max", (3,)),
    Check("留出", "cam1 自投影角点", "camera_evaluation.json: mono.cam1.heldout_px.n",
          "至少 64 个", "min", (64,)),
    Check("留出", "cam1 留出自投影 RMS", "camera_evaluation.json: mono.cam1.heldout_px.rms",
          "不超过 3 px", "max", (3,)),
    Check("留出", "cam0→cam1 角点", "camera_evaluation.json: stereo.heldout_cross_projection.cam0_pose_to_cam1_px.n",
          "至少 64 个", "min", (64,)),
    Check("留出", "cam0→cam1 RMS", "camera_evaluation.json: stereo.heldout_cross_projection.cam0_pose_to_cam1_px.rms",
          "不超过 5 px", "max", (5,)),
    Check("留出", "cam1→cam0 角点", "camera_evaluation.json: stereo.heldout_cross_projection.cam1_pose_to_cam0_px.n",
          "至少 64 个", "min", (64,)),
    Check("留出", "cam1→cam0 RMS", "camera_evaluation.json: stereo.heldout_cross_projection.cam1_pose_to_cam0_px.rms",
          "不超过 5 px", "max", (5,)),
    Check("交付", "参数文件", "result/camera.yaml；result/camera_evaluation.json",
          "两个文件齐全；camera.yaml 可通过结构及数值校验", "yes"),
    Check("复核", "径向误差分布", "camera_evaluation.json: heldout_evaluation.radial_10px；验证图",
          "按光心起算展示半径与误差；异常半径区间有处理结论。本项为人工复核，无程序数值门限", "yes"),
]


STEP2 = [
    Check("输入", "IMU 数据", "原始 imu_NNN.csv；Step2 输入日志",
          "至少 100 条有效采样；前 7 列为有限数值", "yes"),
    Check("输入", "IMU 时间戳", "原始 imu_NNN.csv: timestamp_ns",
          "各分段合并后严格递增", "yes"),
    Check("静止筛选", "角速度模长滑动均值门限", "imu_evaluation.json: requirements.gyro_threshold_rad_s",
          "筛选规则为角速度模长滑动均值 <0.015 rad/s；配置值等于 0.015", "eq", (0.015,)),
    Check("静止筛选", "加速度模长滑动标准差门限", "imu_evaluation.json: requirements.accel_spread_threshold_m_s2",
          "加速度模长经 0.5 s 平滑后，1 s 滑动标准差 <0.025 m/s²；配置值等于 0.025", "eq", (0.025,)),
    Check("静止筛选", "单段最短时长", "imu_evaluation.json: requirements.minimum_static_window_s",
          "等于 0.3 s", "eq", (0.3,)),
    Check("静止数据", "有效静止状态", "imu_evaluation.json: static.has_static",
          "为 true（填写“是”）", "yes"),
    Check("静止数据", "累计静止时长", "imu_evaluation.json: static.seconds",
          "至少 5 s", "min", (5,)),
    Check("六面拟合", "加速度计拟合", "imu_evaluation.json: accelerometer_fit.status",
          "为 ok（填写“是”）", "yes"),
    Check("六面拟合", "姿态覆盖", "imu_evaluation.json: accelerometer_static_cleanup.pose_clusters",
          "恰好覆盖 6 面", "eq", (6,)),
    Check("六面拟合", "缺失面", "imu_evaluation.json: accelerometer_static_cleanup.missing_faces",
          "为空列表（填写“是”）", "yes"),
    Check("六面拟合", "重力 RMS", "imu_evaluation.json: accelerometer_fit.gravity_rms_m_s2",
          "不超过 0.02 m/s²", "max", (0.02,)),
    Check("六面拟合", "重力最大残差", "imu_evaluation.json: accelerometer_fit.gravity_max_m_s2",
          "不超过 0.05 m/s²", "max", (0.05,)),
    Check("参数", "陀螺仪零偏", "imu.yaml: gyroscope.bias_rad_s",
          "存在且为 3 个有限数值", "yes"),
    Check("参数", "加速度计校正", "imu.yaml: accelerometer.bias_m_s2 / correction_matrix / status",
          "偏置为有限 3 向量，校正矩阵为有限 3×3 且行列式大于 0，status=ok", "yes"),
    Check("结论", "Step2 质量门", "imu_evaluation.json: qualified",
          "为 true（填写“是”）", "yes"),
    Check("交付", "参数文件", "result/imu.yaml；result/imu_evaluation.json",
          "两个文件齐全；imu.yaml schema_version=2 且可通过校验", "yes"),
]


STEP3 = [
    Check("前置", "Step1 报告", "camera.yaml；camera_evaluation.json",
          "文件齐全且 Step1 的留出质量门全部通过", "yes"),
    Check("前置", "Step2 报告", "imu.yaml；imu_evaluation.json",
          "文件齐全且 imu_evaluation.qualified=true", "yes"),
    Check("输入", "动态录制", "双目视频/CSV；imu_NNN.csv",
          "三路数据齐全；时间戳有效，IMU 至少 100 条", "yes"),
    Check("输入", "三路时间重叠", "原始相机/IMU 时间戳；Step3 输入日志",
          "至少 5 s", "min", (5,)),
    Check("输入", "设备身份与分辨率", "动态录制 manifest.json；Step1/2 YAML；原始视频",
          "有序列号时三者一致；两目视频尺寸分别等于 Step1 输出", "yes"),
    Check("输入", "尾帧裁齐", "result/local/submission.json: original_camera_frames / uploaded_camera_frames",
          "上传两目帧数一致；若裁齐，差异只来自录制尾部", "yes"),
    Check("锁定参数", "相机内参与模型", "云端 camchain-imucam.yaml；Step1 camera.yaml",
          "两目模型、分辨率、内参与 KB4 系数与 Step1 一致", "yes"),
    Check("锁定参数", "双目外参", "云端 camchain-imucam.yaml；Step1 stereo.T_cam1_cam0",
          "云端双目变换与本地锁定外参一致", "yes"),
    Check("位姿", "相机-IMU 变换", "云端 camchain-imucam.yaml: cam0/cam1.T_cam_imu",
          "两个 4×4 刚体变换有效，且与锁定双目变换相容", "yes"),
    Check("位姿", "cam0 时间偏移", "云端 camchain-imucam.yaml: cam0.timeshift_cam_imu",
          "有限数值且绝对值不超过 1 s", "absmax", (1,)),
    Check("位姿", "cam1 时间偏移", "云端 camchain-imucam.yaml: cam1.timeshift_cam_imu",
          "有限数值且绝对值不超过 1 s", "absmax", (1,)),
    Check("质量", "cam0 Kalibr 重投影 Mean", "step3_quality_report.json: checks[name=cam0_reprojection_mean_px].value",
          "不超过 2 px", "max", (2,)),
    Check("质量", "cam1 Kalibr 重投影 Mean", "step3_quality_report.json: checks[name=cam1_reprojection_mean_px].value",
          "不超过 2 px", "max", (2,)),
    Check("质量", "Kalibr 陀螺仪残差 Mean", "step3_quality_report.json: checks[name=gyroscope_mean_rad_s].value",
          "不超过 0.01 rad/s", "max", (0.01,)),
    Check("质量", "Kalibr 加速度计残差 Mean", "step3_quality_report.json: checks[name=accelerometer_mean_m_s2].value",
          "不超过 0.2 m/s²", "max", (0.2,)),
    Check("质量", "双相机时间偏移差", "step3_quality_report.json: camera_timeshift_delta_s",
          "不超过 0.005 s", "max", (0.005,)),
    Check("结论", "Step3 质量门", "step3_quality_report.json: qualified",
          "为 true（填写“是”）", "yes"),
    Check("交付", "最终参数", "result/calibration.yaml",
          "质量门合格后发布；包含 Step1 双目、Step2 IMU、相机-IMU 位姿及时间偏移", "yes"),
]


HEADER = ("序号", "类别", "审核对象", "指标 / 证据字段", "合格标准", "实际值", "判定", "证据文件 / 备注")
INK = "20313D"
TEAL = "126E77"
GREEN = "287D59"
AMBER = "B8751A"
RED = "B54343"
LIGHT = "F3F7F8"
INPUT = "FFF4D6"
LINE = "D7E1E5"


def result_formula(row: int, check: Check) -> str:
    cell = f"F{row}"
    if check.kind == "yes":
        condition = f'{cell}="是"'
    else:
        values = [f"{value:.12g}" for value in check.bounds]
        if check.kind == "min":
            condition = f"AND(ISNUMBER({cell}),{cell}>={values[0]})"
        elif check.kind == "max":
            condition = f"AND(ISNUMBER({cell}),{cell}<={values[0]})"
        elif check.kind == "eq":
            condition = f"AND(ISNUMBER({cell}),{cell}={values[0]})"
        elif check.kind == "range":
            condition = f"AND(ISNUMBER({cell}),{cell}>={values[0]},{cell}<={values[1]})"
        elif check.kind == "absmax":
            condition = f"AND(ISNUMBER({cell}),ABS({cell})<={values[0]})"
        else:
            raise ValueError(f"unknown check kind: {check.kind}")
    return f'=IF({cell}="","待审核",IF({condition},"合格","不合格"))'


def make_sheet(workbook: Workbook, name: str, title: str, source: str,
               checks: list[Check], tab_color: str) -> None:
    ws = workbook.create_sheet(name)
    ws.sheet_properties.tabColor = tab_color
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    widths = (18, 13, 23, 62, 48, 16, 13, 42)
    for index, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(index)].width = width

    ws.merge_cells("A1:H1")
    ws["A1"] = title
    ws["A1"].font = Font(name="Microsoft YaHei", size=17, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor=INK)
    ws["A1"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[1].height = 38

    ws.merge_cells("A2:H2")
    ws["A2"] = source
    ws["A2"].font = Font(name="Microsoft YaHei", size=10, color="FFFFFF")
    ws["A2"].fill = PatternFill("solid", fgColor=TEAL)
    ws["A2"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[2].height = 25

    for label_cell, value in (("A4", "设备标识/序列号"), ("D4", "审核人"), ("G4", "审核结论"),
                              ("A5", "录制 / 结果目录"), ("G5", "审核日期"),
                              ("A6", "证据目录")):
        ws[label_cell] = value
        ws[label_cell].font = Font(name="Microsoft YaHei", size=10, bold=True, color=INK)
        ws[label_cell].fill = PatternFill("solid", fgColor=LIGHT)
        ws[label_cell].alignment = Alignment(vertical="center", horizontal="center")

    ws.merge_cells("B4:C4")
    ws.merge_cells("E4:F4")
    ws.merge_cells("B5:F5")
    ws.merge_cells("B6:H6")
    for address in ("B4", "E4", "B5", "H5", "B6"):
        ws[address].fill = PatternFill("solid", fgColor=INPUT)
        ws[address].font = Font(name="Microsoft YaHei", size=10, color=INK)
        ws[address].alignment = Alignment(vertical="center", indent=1)
    ws["H5"].number_format = "yyyy-mm-dd"
    for row in (4, 5, 6):
        ws.row_dimensions[row].height = 27

    ws.merge_cells("A7:H7")
    ws["A7"] = "审核结论包含人工核查；过程与复核项用于记录可追溯性，程序质量门限以对应 Step 脚本为准。"
    ws["A7"].font = Font(name="Microsoft YaHei", size=9, color="576B74")
    ws["A7"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[7].height = 24

    ws.merge_cells("A8:H8")
    ws["A8"] = "黄色单元格填写实际值；JSON true / 条件成立填“是”，否则填“否”。空白为待审核；任一项不合格则本步骤不合格。"
    ws["A8"].font = Font(name="Microsoft YaHei", size=10, color=INK)
    ws["A8"].fill = PatternFill("solid", fgColor="E7F2F2")
    ws["A8"].alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[8].height = 28

    for column, heading in enumerate(HEADER, 1):
        cell = ws.cell(9, column, heading)
        cell.fill = PatternFill("solid", fgColor=INK)
        cell.font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
        cell.alignment = Alignment(vertical="center", horizontal="center", wrap_text=True)
    ws.row_dimensions[9].height = 32

    last = 9 + len(checks)
    yes_validation = DataValidation(type="list", formula1='"是,否"', allow_blank=True)
    yes_validation.error = "请从下拉列表选择“是”或“否”。"
    yes_validation.errorTitle = "审核值无效"
    yes_validation.showErrorMessage = True
    number_validation = DataValidation(type="decimal", operator="between",
                                       formula1="-1000000000000", formula2="1000000000000",
                                       allow_blank=True)
    number_validation.error = "请输入数值，不要填写单位。"
    number_validation.errorTitle = "审核值无效"
    number_validation.showErrorMessage = True
    ws.add_data_validation(yes_validation)
    ws.add_data_validation(number_validation)
    edge = Border(bottom=Side(style="hair", color=LINE))

    for offset, check in enumerate(checks, 1):
        row = 9 + offset
        values = (offset, check.category, check.subject, check.evidence,
                  check.criterion, None, result_formula(row, check), None)
        for column, value in enumerate(values, 1):
            cell = ws.cell(row, column, value)
            cell.border = edge
            cell.font = Font(name="Microsoft YaHei", size=10, color=INK,
                             bold=column == 3)
            cell.alignment = Alignment(vertical="center", wrap_text=True,
                                       horizontal="center" if column in (1, 2, 6, 7) else "left")
            if offset % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="F7FAFA")
        ws.cell(row, 6).fill = PatternFill("solid", fgColor=INPUT)
        ws.cell(row, 8).fill = PatternFill("solid", fgColor="F8FBFA")
        ws.row_dimensions[row].height = 42 if len(check.evidence) > 62 or len(check.criterion) > 43 else 34
        (yes_validation if check.kind == "yes" else number_validation).add(ws.cell(row, 6))

    ws["H4"] = (f'=IF(COUNTIF(G10:G{last},"不合格")>0,"不合格",'
                f'IF(OR(B4="",E4="",B5="",H5="",'
                f'COUNTIF(G10:G{last},"待审核")>0),"待审核","合格"))')
    ws["H4"].font = Font(name="Microsoft YaHei", size=11, bold=True, color=INK)
    ws["H4"].alignment = Alignment(vertical="center", horizontal="center")
    ws["H4"].fill = PatternFill("solid", fgColor="FFF4D6")

    for color, value, fill in ((GREEN, "合格", "E5F4EA"),
                               (RED, "不合格", "FCE9E7"),
                               (AMBER, "待审核", "FFF2D8")):
        style = PatternFill("solid", fgColor=fill)
        font = Font(name="Microsoft YaHei", bold=True, color=color)
        ws.conditional_formatting.add(
            f"G10:G{last}", FormulaRule(formula=[f'G10="{value}"'], fill=style, font=font)
        )
        ws.conditional_formatting.add(
            "H4", FormulaRule(formula=[f'H4="{value}"'], fill=style, font=font)
        )

    summary_row = last + 2
    ws.merge_cells(start_row=summary_row, start_column=1,
                   end_row=summary_row, end_column=8)
    ws.cell(summary_row, 1, "复核意见 / 异常处理记录")
    ws.cell(summary_row, 1).font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
    ws.cell(summary_row, 1).fill = PatternFill("solid", fgColor=TEAL)
    ws.cell(summary_row, 1).alignment = Alignment(vertical="center", indent=1)
    ws.row_dimensions[summary_row].height = 25
    ws.merge_cells(start_row=summary_row + 1, start_column=1,
                   end_row=summary_row + 2, end_column=8)
    ws.cell(summary_row + 1, 1).fill = PatternFill("solid", fgColor=INPUT)
    ws.cell(summary_row + 1, 1).alignment = Alignment(vertical="top", wrap_text=True, indent=1)
    ws.row_dimensions[summary_row + 1].height = 36
    ws.row_dimensions[summary_row + 2].height = 36

    ws.auto_filter.ref = f"A9:H{last}"
    ws.print_title_rows = "1:9"
    ws.print_area = f"A1:H{summary_row + 2}"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.oddFooter.center.text = "第 &P 页 / 共 &N 页"


def build(output: Path) -> None:
    workbook = Workbook()
    workbook.remove(workbook.active)
    workbook.calculation = CalcProperties(calcMode="auto", fullCalcOnLoad=True)
    make_sheet(workbook, "Step1_双目", "Step1｜双目相机标定审核",
               "依据：step1_camera.py、step1_pipeline.py、step3_imu_camera.py 的输入及质量门限",
               STEP1, "126E77")
    make_sheet(workbook, "Step2_IMU", "Step2｜IMU 静态标定审核",
               "依据：step2_imu.py、common.py 的静止、六面及参数校验条件",
               STEP2, "287D59")
    make_sheet(workbook, "Step3_联合", "Step3｜相机-IMU 联合标定审核",
               "依据：step3_imu_camera.py、common.py 的输入、锁定参数及云端质量门限",
               STEP3, "B8751A")
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

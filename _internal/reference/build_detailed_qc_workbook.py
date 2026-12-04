"""Build a detailed, independent three-step calibration quality workbook.

The existing evaluation workbook is read only as a specification.  This
generator creates a new template and never opens the existing file for write.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.workbook.properties import CalcProperties

import build_independent_evaluation_template as radial


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "三步标定详细质检表_20261126.xlsx"
SOURCE_BOOK = HERE / "标定评价表_Step1径向_Step2结果_Step3沿用E1_20261125.xlsx"

INK = "24323B"
TEAL = "126E77"
GREEN = "287D59"
AMBER = "B8751A"
RED = "B54343"
PALE = "F3F7F8"
INPUT = "FFF4D6"
LINE = "D7E1E5"
WHITE = "FFFFFF"
FONT = "Microsoft YaHei"


@dataclass(frozen=True)
class Metric:
    group: str
    name: str
    source: str
    unit: str
    limit: float | str
    kind: str
    provenance: str
    explanation: str


def style_sheet(ws, widths: dict[str, int], *, zoom: int = 85) -> None:
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = zoom
    ws.freeze_panes = None
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0


def merged(ws, area: str, value: str, fill: str = PALE, *, bold: bool = False,
           color: str = INK, height: int | None = None, size: int = 10) -> None:
    ws.merge_cells(area)
    cell = ws[area.split(":")[0]]
    cell.value = value
    cell.fill = PatternFill("solid", fgColor=fill)
    cell.font = Font(name=FONT, size=size, bold=bold, color=color)
    cell.alignment = Alignment(vertical="center", wrap_text=True, indent=1)
    if height is not None:
        ws.row_dimensions[cell.row].height = height


def title(ws, area: str, value: str) -> None:
    merged(ws, area, value, INK, bold=True, color=WHITE, height=40, size=17)


def section(ws, area: str, value: str) -> None:
    merged(ws, area, value, TEAL, bold=True, color=WHITE, height=29, size=11)


def header(ws, row: int, values: tuple[str, ...]) -> None:
    for col, value in enumerate(values, 1):
        cell = ws.cell(row, col, value)
        cell.fill = PatternFill("solid", fgColor=INK)
        cell.font = Font(name=FONT, size=10, bold=True, color=WHITE)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(bottom=Side(style="thin", color=LINE))
    ws.row_dimensions[row].height = 43


def input_cell(cell, *, fmt: str | None = None) -> None:
    cell.fill = PatternFill("solid", fgColor=INPUT)
    cell.font = Font(name=FONT, size=10, color=INK)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(bottom=Side(style="thin", color=LINE))
    if fmt:
        cell.number_format = fmt


def normal_cell(cell, *, bold: bool = False, centered: bool = False) -> None:
    cell.font = Font(name=FONT, size=10, bold=bold, color=INK)
    cell.alignment = Alignment(horizontal="center" if centered else "left",
                               vertical="center", wrap_text=True)
    cell.border = Border(bottom=Side(style="thin", color=LINE))


def status_cell(cell) -> None:
    cell.fill = PatternFill("solid", fgColor=PALE)
    cell.font = Font(name=FONT, size=10, bold=True, color=INK)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def status_colors(ws, area: str, anchor: str) -> None:
    for label, fill, color in (
        ("通过", "E5F4EA", GREEN),
        ("合格", "E5F4EA", GREEN),
        ("不通过", "FCE9E7", RED),
        ("超限", "FCE9E7", RED),
        ("不可判定", "FFF2D8", AMBER),
        ("待填", "FFF2D8", AMBER),
        ("待标准", "FFF2D8", AMBER),
    ):
        ws.conditional_formatting.add(
            area,
            FormulaRule(formula=[f'{anchor}="{label}"'],
                        fill=PatternFill("solid", fgColor=fill),
                        font=Font(name=FONT, bold=True, color=color)),
        )


def yes_no(ws, cells: list[str]) -> None:
    validation = DataValidation(type="list", formula1='"是,否"', allow_blank=True)
    validation.showErrorMessage = True
    ws.add_data_validation(validation)
    for address in cells:
        validation.add(ws[address])


def metric_status(row: int, kind: str) -> str:
    value, limit = f"D{row}", f"F{row}"
    if kind == "max":
        condition = f"AND(ISNUMBER({value}),{value}>=0,{value}<={limit})"
    elif kind == "min":
        condition = f"AND(ISNUMBER({value}),{value}>={limit})"
    elif kind == "positive":
        condition = f"AND(ISNUMBER({value}),{value}>0)"
    elif kind == "yes":
        condition = f'{value}="是"'
    elif kind == "equals":
        condition = f"{value}={limit}"
    else:
        raise ValueError(kind)
    return f'=IF({value}="","待填",IF({condition},"通过","不通过"))'


def add_metric_rows(ws, first: int, metrics: tuple[Metric, ...]) -> int:
    for row, metric in enumerate(metrics, first):
        for col, value in ((1, metric.group), (2, metric.name), (3, metric.source),
                           (5, metric.unit), (6, metric.limit), (7, metric.provenance),
                           (9, metric.explanation)):
            ws.cell(row, col, value)
            normal_cell(ws.cell(row, col), bold=col == 2, centered=col in (1, 5, 6, 7))
        ws.merge_cells(start_row=row, start_column=9, end_row=row, end_column=12)
        input_cell(ws.cell(row, 4), fmt="0.000000" if metric.kind != "yes" else None)
        ws.cell(row, 8, metric_status(row, metric.kind))
        status_cell(ws.cell(row, 8))
        ws.row_dimensions[row].height = 38 if len(metric.explanation) > 45 else 32
    if metrics:
        status_colors(ws, f"H{first}:H{first + len(metrics) - 1}", f"H{first}")
    return first + len(metrics)


def summary_formula(status_range: str) -> str:
    return (f'=IF(COUNTIF({status_range},"不通过")>0,"不通过",'
            f'IF(COUNTIF({status_range},"通过")=ROWS({status_range}),"通过","待填"))')


def overview(wb: Workbook) -> None:
    ws = wb.active
    ws.title = "审核总览"
    ws.sheet_properties.tabColor = INK
    style_sheet(ws, {"A": 19, "B": 25, "C": 20, "D": 21, "E": 22, "F": 22,
                     "G": 21, "H": 22, "I": 22, "J": 20, "K": 20, "L": 25})
    title(ws, "A1:L1", "三步标定 | 详细质量审核与放行记录")
    merged(ws, "A2:L2", "新版独立模板；旧评价表保留。黄色单元格填写实测值；灰色单元格计算判定。未获得独立真值时，不把内部残差解释为物理准确度。", height=39)
    for address, label in (("A4", "设备序列号"), ("D4", "审核人"),
                           ("G4", "审核日期"), ("J4", "版本 / 批次")):
        ws[address] = label
        normal_cell(ws[address], bold=True)
    for area in ("B4:C4", "E4:F4", "H4:I4", "K4:L4"):
        merged(ws, area, "", INPUT)
    ws.row_dimensions[4].height = 32
    for row, label, target in (
        (6, "Step1 径向与双目位姿", "'Step1_径向与位姿'!J110"),
        (7, "Step2 IMU 结果与单轴回环", "'Step2_结果与回环'!H3"),
        (8, "Step3 联合标定与 LED 时偏", "'Step3_位姿与时偏'!H3"),
    ):
        merged(ws, f"A{row}:F{row}", label, PALE, bold=True, height=34)
        ws.merge_cells(start_row=row, start_column=7, end_row=row, end_column=9)
        ws.cell(row, 7, f"={target}")
        status_cell(ws.cell(row, 7))
        ws.merge_cells(start_row=row, start_column=10, end_row=row, end_column=12)
        input_cell(ws.cell(row, 10))
        ws.cell(row, 10).comment = Comment("填写审核备注、复核人或偏差处理单号。", "DataProcess")
    merged(ws, "A10:F10", "综合审核结论", TEAL, bold=True, color=WHITE, height=34)
    ws.merge_cells("G10:I10")
    ws["G10"] = ('=IF(COUNTIF(G6:G8,"不通过")>0,"不通过",'
                 'IF(COUNTIF(G6:G8,"不可判定")>0,"不可判定",'
                 'IF(OR(B4="",B4<>\'Step1_径向与位姿\'!B3,'
                 'B4<>\'Step2_结果与回环\'!B3,'
                 'B4<>\'Step3_位姿与时偏\'!B3),"待设备号",'
                 'IF(COUNTIF(G6:G8,"通过")=3,"通过","待填"))))')
    status_cell(ws["G10"])
    ws.merge_cells("J10:L10")
    input_cell(ws["J10"])
    ws["J10"].comment = Comment("人工最终决定及签名；公式结论仅针对表中已定义的指标。", "DataProcess")
    status_colors(ws, "G6:G10", "G6")
    section(ws, "A12:L12", "审核口径")
    for row, text in (
        (13, "代码门槛：当前程序中已有的最低质量门；复核线：现有审核标准或本表暂行工程线。两类门槛分别标注，不互相替代。"),
        (14, "Step1 的 FOA 范围须由同一批留出角点和目标相机 KB4 参数计算；它是覆盖诊断列，当前无独立角度放行线。"),
        (15, "Step2 机械臂回环只验证所选旋转轴的动态陀螺表现；加速度计交叉轴和其他旋转轴仍需独立试验。"),
        (16, "Step3 LED 的绝对时偏核验必须用实际出光的 IMU 同钟参考；仅左右相机的 LED 画面只能核对双目相对时差。"),
        (17, "相机时间戳预修正、曝光时刻定义和滚动快门行延迟须统一到同一时间域，再比较 Step3 与 LED 拟合时偏。"),
        (18, f"原件：{SOURCE_BOOK.name}。本表为独立扩展版，已重新建立 Step2 判定公式。"),
    ):
        merged(ws, f"A{row}:L{row}", text, WHITE if row % 2 else PALE, height=31)
    ws.print_area = "A1:L18"


def step1(wb: Workbook) -> None:
    radial._step1_sheet(wb, include_foa=True)
    ws = wb.worksheets[-1]
    ws.title = "Step1_径向与位姿"
    for chart in ws._charts:
        for series in chart.series:
            series.val.numRef.f = series.val.numRef.f.replace(
                "'Step1_径向评价'", "'Step1_径向与位姿'")
            series.cat.numRef.f = series.cat.numRef.f.replace(
                "'Step1_径向评价'", "'Step1_径向与位姿'")
    ws.sheet_properties.tabColor = TEAL
    ws["A4"] = "径向判定"
    ws["A2"] = ("像素半径 r 从目标图像几何中心起算；R 为画面半对角线。"
                 "FOA（°）填该半径带同一批留出角点的 KB4 离轴角范围；"
                 "交叉投影按目标相机计算。FOA 当前仅作覆盖诊断。")
    ws.row_dimensions[2].height = 37
    for row, camera in ((7, "cam0 / 左"), (27, "cam1 / 右"),
                        (47, "cam1 / 右"), (67, "cam0 / 左")):
        ws[f"D{row}"].comment = Comment(
            f"使用目标相机 {camera} 在 camera.yaml 中的 K/D，"
            "将该带每个留出角点的畸变半径"
            " rho 代入 KB4 方程 rho=theta*(1+k1*theta²+k2*theta⁴+k3*theta⁶+k4*theta⁸)，"
            "仅在标定有效的单调可逆分支反解 theta（°）；超出有效域则记为不可用。"
            "填本带有效角点的最小值–最大值，不能用 r/R 或图像宽高近似。",
            "DataProcess",
        )
    section(ws, "A87:J87", "双目相对位姿 | 结果与独立标准")
    header(ws, 88, ("审核对象", "", "标定结果", "", "", "", "", "评价标准 / 依据", "", ""))
    ws.merge_cells("A89:B89")
    ws["A89"] = "T_cam1_cam0 (R,t)"
    normal_cell(ws["A89"], bold=True)
    ws.merge_cells("C89:G89")
    input_cell(ws["C89"])
    ws["C89"].comment = Comment("填 camera.yaml: stereo.T_cam1_cam0 的 4x4 矩阵，或 R 与 t（m）。", "DataProcess")
    ws.merge_cells("H89:J89")
    input_cell(ws["H89"])
    ws["H89"].comment = Comment("填写针对该设备的外部位姿真值、允许旋转/平移误差及标准编号。原表该项标准待填。", "DataProcess")
    ws.row_dimensions[89].height = 62
    ws.merge_cells("A90:B90")
    ws["A90"] = "位姿人工结论"
    normal_cell(ws["A90"], bold=True)
    merged(ws, "C90:G90", "", PALE)
    ws.merge_cells("H90:J90")
    input_cell(ws["H90"])
    yes_no(ws, ["H90"])
    ws.row_dimensions[90].height = 33
    merged(ws, "A91:J91", "位姿应与独立测量或重复装夹结果比较；仅检查矩阵是否可逆、基线非零，不能证明外参物理准确。", PALE, height=32)
    section(ws, "A95:J95", "四方向留出集总体误差 | Mean / RMS / P95")
    header(ws, 96, ("方向", "指标", "实测值", "单位", "复核上限", "取值口径", "", "", "判定", "标准属性"))
    ws.merge_cells("F96:H96")
    groups = (
        ("左单目", "mono.cam0.heldout_px", (0.8, 1.0, 2.0)),
        ("右单目", "mono.cam1.heldout_px", (0.8, 1.0, 2.0)),
        ("左投右", "stereo.heldout_cross_projection.cam0_pose_to_cam1_px", (1.0, 1.5, 2.5)),
        ("右投左", "stereo.heldout_cross_projection.cam1_pose_to_cam0_px", (1.0, 1.5, 2.5)),
    )
    row = 97
    for direction, path, limits in groups:
        for metric, suffix, limit in zip(("Mean", "RMS", "P95"),
                                         ("mean", "rms", "p95"), limits):
            ws.cell(row, 1, direction)
            ws.cell(row, 2, metric)
            ws.cell(row, 4, "px")
            ws.cell(row, 5, limit)
            ws.cell(row, 6, f"camera_evaluation.json: {path}.{suffix}")
            ws.merge_cells(start_row=row, start_column=6, end_row=row, end_column=8)
            ws.cell(row, 9, (f'=IF(C{row}="","待填",'
                             f'IF(AND(ISNUMBER(C{row}),C{row}>=0,'
                             f'C{row}<=E{row}),"通过","不通过"))'))
            ws.cell(row, 10, "现有审核线")
            for column in (1, 2, 4, 5, 6, 10):
                normal_cell(ws.cell(row, column), bold=column == 1,
                            centered=column in (2, 4, 5, 10))
            input_cell(ws.cell(row, 3), fmt="0.000")
            status_cell(ws.cell(row, 9))
            ws.row_dimensions[row].height = 40
            row += 1
    status_colors(ws, "I97:I108", "I97")
    merged(ws, "A109:J109", "每点 e_i=||u_obs-u_proj||（px）；Mean=Σe_i/n，RMS=√(Σe_i²/n)，P95 为 e_i 的 95 分位。三项须来自同一独立留出集，不能用分带汇总反推。", PALE, height=40)
    ws.merge_cells("A110:I110")
    ws["A110"] = "Step1 综合：径向覆盖、总体误差与双目相对位姿均完成审核"
    normal_cell(ws["A110"], bold=True)
    ws["J110"] = ('=IF(OR(B4="超限",COUNTIF(I97:I108,"不通过")>0,H90="否"),'
                  '"不通过",IF(B4<>"合格","待填",'
                  'IF(COUNTIF(I97:I108,"通过")<12,"待填",'
                  'IF(C89="","待填",IF(H89="","待标准",'
                  'IF(H90="是","通过","待填"))))))')
    status_cell(ws["J110"])
    status_colors(ws, "J110", "J110")
    ws.row_dimensions[110].height = 36
    ws.print_area = "A1:J110"
    ws.freeze_panes = None


STEP2_METRICS = (
    Metric("结果门", "输出 quality flag", "imu_evaluation.json: qualified", "是/否", "是", "yes", "代码门槛", "最终结果须 qualified=true。"),
    Metric("静止", "有效静止", "imu_evaluation.json: static.has_static", "是/否", "是", "yes", "代码门槛", "存在满足静止识别条件的窗口。"),
    Metric("静止", "累计静止时长", "static.seconds", "s", 5, "min", "代码门槛", "当前 Step2 程序要求至少 5 s；审核可另设更高覆盖要求。"),
    Metric("六面", "有效姿态簇数", "accelerometer_static_cleanup.pose_clusters", "个", 6, "min", "代码门槛", "同时确认 missing_faces 为空；仅数量够 6 不足以替代方向核查。"),
    Metric("六面", "无缺失面", "accelerometer_static_cleanup.missing_faces", "是/否", "是", "yes", "代码门槛", "六个方向均有有效静止姿态。"),
    Metric("拟合", "加计状态 ok", "accelerometer_fit.status", "是/否", "是", "yes", "代码门槛", "status=ok 时填“是”。"),
    Metric("拟合", "重力残差 RMS", "accelerometer_fit.gravity_rms_m_s2", "m/s²", 0.02, "max", "代码门槛", "仅为拟合/评价窗口内部残差，需独立复测判断泛化。"),
    Metric("拟合", "重力最大残差", "accelerometer_fit.gravity_max_m_s2", "m/s²", 0.05, "max", "代码门槛", "最大绝对重力模长残差。"),
    Metric("静止复核", "陀螺三轴 RMS 最大值", "max(static.gyro_rms_rad_s)", "rad/s", 0.01, "max", "复核线", "由 3 个轴 RMS 取最大，不能用平均值代替。"),
    Metric("Allan", "陀螺噪声密度", "allan.gyro.noise_density", "rad/s/√Hz", 0.001, "max", "复核线", "短静止片段的随机游走项可能仅是上界。"),
    Metric("Allan", "加计噪声密度", "allan.accel.noise_density", "m/s²/√Hz", 0.01, "max", "复核线", "以评估文件中测得值为准。"),
    Metric("参数", "最大 |陀螺偏置|", "max(abs(imu.yaml: gyroscope.bias_rad_s))", "rad/s", 0.01, "max", "复核线", "三轴取绝对值最大。"),
    Metric("参数", "最大 |加计偏置|", "max(abs(imu.yaml: accelerometer.bias_m_s2))", "m/s²", 0.2, "max", "复核线", "三轴取绝对值最大。"),
    Metric("参数", "最大 |加计尺度-1|", "max(abs(imu.yaml: accelerometer.scale-1))", "1", 0.05, "max", "复核线", "三个尺度与 1 的最大偏差。"),
    Metric("参数", "校正矩阵 det(M)", "det(imu.yaml: accelerometer.correction_matrix)", "1", 0, "positive", "复核线", "正行列式只确认矩阵方向和非退化，不保证精度。"),
)


def step2(wb: Workbook) -> None:
    ws = wb.create_sheet("Step2_结果与回环")
    ws.sheet_properties.tabColor = GREEN
    style_sheet(ws, {"A": 16, "B": 27, "C": 44, "D": 18, "E": 17, "F": 18,
                     "G": 17, "H": 18, "I": 18, "J": 18, "K": 18, "L": 18})
    title(ws, "A1:L1", "Step2 | IMU 结果审核与机械臂回环")
    merged(ws, "A2:L2", "仅按输出结果和独立机械臂验证评价；黄色填实际值。静态拟合残差通过不能证明陀螺尺度和加速度交叉轴准确。", height=34)
    ws["A3"] = "设备号"
    normal_cell(ws["A3"], bold=True)
    ws.merge_cells("B3:D3")
    input_cell(ws["B3"])
    ws["E3"] = "综合判定"
    normal_cell(ws["E3"], bold=True)
    ws.merge_cells("H3:J3")
    ws["H3"] = ('=IF(OR(H24="不通过",G55="不通过"),"不通过",'
                'IF(B3="","待填",IF(AND(H24="通过",G55="通过"),'
                '"通过","待填")))')
    status_cell(ws["H3"])
    ws.row_dimensions[3].height = 33
    section(ws, "A5:L5", "1. 单份结果：数值、输出字段、代码门槛与复核线")
    header(ws, 6, ("类别", "指标", "取值口径", "实测值", "单位", "上限/下限", "标准属性", "判定", "计算说明 / 审核解释", "", "", ""))
    add_metric_rows(ws, 8, STEP2_METRICS)
    ws["F22"] = 0
    ws["A24"] = "单份结果综合"
    normal_cell(ws["A24"], bold=True)
    ws["H24"] = summary_formula("H8:H22")
    status_cell(ws["H24"])
    status_colors(ws, "H24", "H24")
    ws.row_dimensions[24].height = 30
    section(ws, "A26:L26", "2. 同一设备的两份独立结果：参数一致性提示（不替代物理真值）")
    ws["A27"] = "结果 A 设备号"
    ws["C27"] = "结果 B 设备号"
    for addr in ("A27", "C27"):
        normal_cell(ws[addr], bold=True)
    for addr in ("B27", "D27"):
        input_cell(ws[addr])
    ws["F27"] = '=IF(OR(B27="",D27=""),"待填",IF(B27=D27,"同设备","不可比较"))'
    status_cell(ws["F27"])
    header(ws, 28, ("类别", "参数", "结果 A", "结果 B", "绝对差", "暂行提醒线", "提示", "单位", "取值说明", "", "", ""))
    parameters = (
        ("陀螺偏置", "X", "rad/s", 0.001), ("陀螺偏置", "Y", "rad/s", 0.001),
        ("陀螺偏置", "Z", "rad/s", 0.001), ("加计偏置", "X", "m/s²", 0.01),
        ("加计偏置", "Y", "m/s²", 0.01), ("加计偏置", "Z", "m/s²", 0.01),
        ("加计尺度", "X", "1", 0.001), ("加计尺度", "Y", "1", 0.001),
        ("加计尺度", "Z", "1", 0.001),
    )
    for row, (group, axis, unit, limit) in enumerate(parameters, 29):
        ws.cell(row, 1, group)
        ws.cell(row, 2, axis)
        ws.cell(row, 6, limit)
        ws.cell(row, 8, unit)
        ws.merge_cells(start_row=row, start_column=9, end_row=row, end_column=12)
        ws.cell(row, 9, "imu.yaml 中同名轴参数；两份须来自同一物理设备的独立运行")
        for col in (1, 2, 6, 8, 9):
            normal_cell(ws.cell(row, col), centered=col in (2, 6, 8))
        input_cell(ws.cell(row, 3), fmt="0.000000")
        input_cell(ws.cell(row, 4), fmt="0.000000")
        ws.cell(row, 5, f'=IF(COUNT(C{row}:D{row})<2,"",ABS(C{row}-D{row}))')
        normal_cell(ws.cell(row, 5), centered=True)
        ws.cell(row, 7, (f'=IF($F$27="不可比较","不可比较",'
                         f'IF($F$27<>"同设备","待填",'
                         f'IF(COUNT(C{row}:D{row})<2,"待填",'
                         f'IF(E{row}<=F{row},"稳定","需复核"))))'))
        status_cell(ws.cell(row, 7))
        ws.row_dimensions[row].height = 31
    ws["G38"] = ('=IF(F27="不可比较","不可比较",IF(COUNTIF(G29:G37,"需复核")>0,'
                 '"需复核",IF(COUNTIF(G29:G37,"稳定")=9,"稳定","待填")))')
    status_cell(ws["G38"])
    ws["B38"] = "参数一致性总提示"
    normal_cell(ws["B38"], bold=True)
    merged(ws, "A39:L39", "同设备多次结果相近只说明参数稳定；重复使用相同输入或只换求解设置不能证明泛化。", PALE, height=29)
    section(ws, "A41:L41", "3. 机械臂单轴 360° 姿态回环 | 外部动态验证")
    merged(ws, "A42:L42", "IMU 随末端绕所选轴自转整圈，首尾各静止 ≥2 s；编码器累计扫角 360±1° 并确认首尾同姿态，陀螺扣除 imu.yaml 零偏后积分。正反各 3 圈。", height=39)
    ws["A43"] = "旋转轴"
    normal_cell(ws["A43"], bold=True)
    input_cell(ws["B43"])
    ws["C43"] = "试验批次（可选）"
    normal_cell(ws["C43"], bold=True)
    ws.merge_cells("D43:L43")
    input_cell(ws["D43"])
    header(ws, 45, ("方向", "圈号", "机械臂闭环误差", "IMU 闭环误差", "机械臂上限", "IMU 上限", "判定", "扫角绝对值 °", "计算说明", "", "", ""))
    for row in range(46, 52):
        ws.cell(row, 1, "正转" if row < 49 else "反转")
        ws.cell(row, 2, (row - 46) % 3 + 1)
        ws.cell(row, 5, 0.2)
        ws.cell(row, 6, 1.0)
        ws.merge_cells(start_row=row, start_column=9, end_row=row, end_column=12)
        ws.cell(row, 9, "e_deg=(360/π)acos(|q_start·q_end|)，填编码器与 IMU 各自闭环角")
        for col in (1, 2, 5, 6, 9):
            normal_cell(ws.cell(row, col), centered=col != 9)
        for col in (3, 4, 8):
            input_cell(ws.cell(row, col), fmt="0.000")
        ws.cell(row, 7, (f'=IF(OR(B43="",C{row}="",D{row}="",H{row}=""),"待填",'
                         f'IF(AND(ISNUMBER(C{row}),ISNUMBER(D{row}),ISNUMBER(H{row}),'
                         f'C{row}>=0,D{row}>=0,C{row}<=E{row},D{row}<=F{row},'
                         f'ABS(H{row}-360)<=1),'
                         '"通过","不通过"))'))
        status_cell(ws.cell(row, 7))
        ws.row_dimensions[row].height = 32
    ws["A53"] = "六圈最大误差"
    normal_cell(ws["A53"], bold=True)
    ws["C53"] = '=IF(COUNT(C46:C51)<6,"",MAX(C46:C51))'
    ws["D53"] = '=IF(COUNT(D46:D51)<6,"",MAX(D46:D51))'
    for col in (3, 4):
        normal_cell(ws.cell(53, col), centered=True)
    ws["G55"] = ('=IF(COUNTIF(G46:G51,"不通过")>0,"不通过",'
                 'IF(AND(B43<>"",COUNTIF(G46:G51,"通过")=6),"通过","待填"))')
    status_cell(ws["G55"])
    ws["B55"] = "单轴回环总判定"
    normal_cell(ws["B55"], bold=True)
    status_colors(ws, "G46:G55", "G46")
    merged(ws, "A57:L57", "回环角换算为度。扫角 360±1°、闭环 1.0°/0.2° 均为本表暂行工程线，并非 Step2 程序门槛。单轴通过不能推论其他轴或加计交叉轴准确。", PALE, height=39)
    ws.print_area = "A1:L57"
    ws.freeze_panes = None


STEP3_METRICS = (
    Metric("代码门", "质量报告 qualified", "step3_quality_report.json: qualified", "是/否", "是", "yes", "代码门槛", "云端质量门全部通过时填“是”。"),
    Metric("重投影", "cam0 Mean", "checks[cam0_reprojection_mean_px].value", "px", 2.0, "max", "代码门槛", "当前 step3_imu_camera.py 上限 2 px。"),
    Metric("重投影", "cam1 Mean", "checks[cam1_reprojection_mean_px].value", "px", 2.0, "max", "代码门槛", "当前 step3_imu_camera.py 上限 2 px。"),
    Metric("IMU 残差", "陀螺 Mean", "checks[gyroscope_mean_rad_s].value", "rad/s", 0.01, "max", "代码门槛", "Kalibr 联合拟合内部角速度残差。"),
    Metric("IMU 残差", "加计 Mean", "checks[accelerometer_mean_m_s2].value", "m/s²", 0.2, "max", "代码门槛", "Kalibr 联合拟合内部加速度残差。"),
    Metric("双目同步", "两目时偏差", "camera_timeshift_delta_s", "s", 0.005, "max", "代码门槛", "只检两目相对一致，不能证明绝对相机-IMU 时偏。"),
    Metric("复核", "cam0 Mean 加严", "同上 cam0 reprojection Mean", "px", 1.0, "max", "SOP 复核线", "旧 SOP ≤1 px；比程序 2 px 门槛更严格。"),
    Metric("复核", "cam1 Mean 加严", "同上 cam1 reprojection Mean", "px", 1.0, "max", "SOP 复核线", "旧 SOP ≤1 px；比程序 2 px 门槛更严格。"),
)


def step3(wb: Workbook) -> None:
    ws = wb.create_sheet("Step3_位姿与时偏")
    ws.sheet_properties.tabColor = AMBER
    style_sheet(ws, {"A": 16, "B": 25, "C": 44, "D": 18, "E": 17, "F": 18,
                     "G": 18, "H": 18, "I": 18, "J": 18, "K": 18, "L": 18})
    title(ws, "A1:L1", "Step3 | 联合标定质量、位姿与 LED 时偏验证")
    merged(ws, "A2:L2", "Step3 输出每目相对 IMU 的时偏：t_imu = t_camera + timeshift_cam_imu。程序的双目差门槛不证明绝对值；LED 须独立测出实际出光时刻。", height=39)
    ws["A3"] = "设备号"
    normal_cell(ws["A3"], bold=True)
    ws.merge_cells("B3:D3")
    input_cell(ws["B3"])
    ws["E3"] = "综合判定"
    normal_cell(ws["E3"], bold=True)
    ws.merge_cells("H3:J3")
    ws["H3"] = ('=IF(OR(H18="不通过",H27="不通过",G39="不通过"),"不通过",'
                'IF(G39="不可判定","不可判定",'
                'IF(B3="","待填",IF(AND(H18="通过",H27="通过",G39="通过"),'
                '"通过","待填"))))')
    status_cell(ws["H3"])
    ws.row_dimensions[3].height = 33
    section(ws, "A5:L5", "1. 联合求解内部残差 | 区分程序门槛与 SOP 复核线")
    header(ws, 6, ("类别", "指标", "取值口径", "实测值", "单位", "上限/下限", "标准属性", "判定", "说明", "", "", ""))
    add_metric_rows(ws, 8, STEP3_METRICS)
    ws["B18"] = "内部质量总判定"
    normal_cell(ws["B18"], bold=True)
    ws["H18"] = summary_formula("H8:H15")
    status_cell(ws["H18"])
    status_colors(ws, "H18", "H18")
    section(ws, "A20:L20", "2. 相对 3D 位姿 | 链闭合及独立外部参考")
    header(ws, 21, ("类别", "指标", "计算 / 来源", "实测值", "单位", "暂行上限", "标准属性", "判定", "解释", "", "", ""))
    pose_metrics = (
        Metric("结构", "双目链旋转闭合差", "T_cam1_imu * inv(T_cam0_imu) 对 Step1 T_cam1_cam0", "°", 0.2, "max", "复核线", "检参数链一致性；不等于外部物理真值。"),
        Metric("结构", "双目链平移闭合差", "同上 SE(3) 平移差", "mm", 2.0, "max", "复核线", "先统一相机坐标系与矩阵方向。"),
        Metric("外部真值", "独立旋转误差", "与独立位姿参考比较 T_cam_imu", "°", 1.0, "max", "暂行外部线", "参考位姿不得由本次求解数据生成。"),
        Metric("外部真值", "独立平移误差", "与独立位姿参考比较 T_cam_imu", "mm", 10.0, "max", "暂行外部线", "装夹基准、坐标约定和不确定度需记录。"),
    )
    add_metric_rows(ws, 22, pose_metrics)
    ws["B27"] = "位姿总判定"
    normal_cell(ws["B27"], bold=True)
    ws["H27"] = summary_formula("H22:H25")
    status_cell(ws["H27"])
    status_colors(ws, "H27", "H27")
    section(ws, "A29:L29", "3. LED 曝光时偏 | 与 IMU 同钟的独立绝对核验")
    merged(ws, "A30:L30", "脉冲发生器驱动 LED，光电二极管记录实际出光到 IMU 时钟域；非周期闪烁覆盖不同帧相位。固定曝光/增益，剔除饱和 ROI。", height=38)
    ws["A31"] = "IMU 同钟参考"
    ws["C31"] = "独立片段数"
    ws["E31"] = "曝光时间戳语义"
    ws["H31"] = "行延迟已处理 / 不适用"
    for addr in ("A31", "C31", "E31", "H31"):
        normal_cell(ws[addr], bold=True)
    for addr in ("B31", "D31", "F31", "I31"):
        input_cell(ws[addr])
    yes_no(ws, ["B31", "I31"])
    timestamp_semantics = DataValidation(
        type="list", formula1='"曝光起点,曝光中点"', allow_blank=True)
    timestamp_semantics.showErrorMessage = True
    ws.add_data_validation(timestamp_semantics)
    timestamp_semantics.add(ws["F31"])
    ws["F31"].comment = Comment("填写“曝光起点”或“曝光中点”；滚动快门需按 LED 所在行补偿读出延迟。", "DataProcess")
    header(ws, 33, ("相机", "Step3 时偏", "LED 独立拟合", "绝对差", "95% CI 半宽", "有效边沿", "单目判定", "单位", "取值说明", "", "", ""))
    for row, camera in ((34, "cam0"), (35, "cam1")):
        ws.cell(row, 1, camera)
        ws.cell(row, 8, "ms")
        ws.merge_cells(start_row=row, start_column=9, end_row=row, end_column=12)
        ws.cell(row, 9, "B: calibration.yaml.timeshift_cam_imu_s ×1000；C: LED 独立拟合")
        for col in (1, 8, 9):
            normal_cell(ws.cell(row, col), centered=col in (1, 8))
        for col in (2, 3, 5, 6):
            input_cell(ws.cell(row, col), fmt="0.000")
        ws.cell(row, 4, f'=IF(COUNT(B{row}:C{row})<2,"",ABS(B{row}-C{row}))')
        normal_cell(ws.cell(row, 4), centered=True)
        ws.cell(row, 7, (
            '=IF($B$31="否","不可判定",'
            'IF(OR($B$31<>"是",AND($F$31<>"曝光起点",$F$31<>"曝光中点"),'
            '$I$31<>"是",'
            f'B{row}="",C{row}="",E{row}="",F{row}=""),"待填",'
            f'IF(AND(ISNUMBER(B{row}),ISNUMBER(C{row}),ISNUMBER(E{row}),'
            f'ISNUMBER(F{row}),D{row}<=2,E{row}>=0,E{row}<=1,'
            f'F{row}=INT(F{row}),F{row}>=50),"通过","不通过")))'))
        status_cell(ws.cell(row, 7))
        ws.row_dimensions[row].height = 39
    ws["A37"] = "双目差值误差"
    normal_cell(ws["A37"], bold=True)
    ws["B37"] = '=IF(COUNT(B34:C35)<4,"",ABS((C34-C35)-(B34-B35)))'
    normal_cell(ws["B37"], centered=True)
    ws["C37"] = "上限 2 ms"
    normal_cell(ws["C37"])
    ws["D37"] = "片段间最大跨度"
    normal_cell(ws["D37"], bold=True)
    input_cell(ws["E37"], fmt="0.000")
    ws["F37"] = "上限 2 ms"
    normal_cell(ws["F37"])
    ws["B39"] = "LED 时偏总判定"
    normal_cell(ws["B39"], bold=True)
    ws["G39"] = (
        '=IF(B31="否","不可判定",IF(OR(B31="",D31="",'
        'AND(F31<>"曝光起点",F31<>"曝光中点"),I31="",'
        'B37="",E37=""),"待填",'
        'IF(OR(G34="不通过",G35="不通过"),"不通过",'
        'IF(AND(B31="是",I31="是",ISNUMBER(D31),D31=INT(D31),D31>=3,'
        'ISNUMBER(E37),E37>=0,E37<=2,B37<=2,G34="通过",G35="通过"),'
        '"通过","不通过"))))')
    status_cell(ws["G39"])
    status_colors(ws, "G34:G39", "G34")
    merged(ws, "A41:L41", "拟合方法：在候选时偏 Δ 下，将二极管波形按每帧曝光窗口积分，预测 LED ROI 亮度；独立最小化预测/观测残差得到 Δ_LED 和 95% CI。", PALE, height=38)
    merged(ws, "A43:L43", "若相机时间戳预先做常数或仿射修正，Step3 与 LED 结果须在同一时间域比较。只有两路图像而无 IMU 同钟光学参考时，绝对时偏不可判定。", PALE, height=38)
    ws.print_area = "A1:L43"
    ws.freeze_panes = None


def build(path: Path = OUTPUT) -> Path:
    wb = Workbook()
    wb.calculation = CalcProperties(calcMode="auto", fullCalcOnLoad=True)
    overview(wb)
    step1(wb)
    step2(wb)
    step3(wb)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


if __name__ == "__main__":
    print(build())

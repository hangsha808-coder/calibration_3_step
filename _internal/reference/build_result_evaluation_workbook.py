"""Build one radial, IMU-result, and existing-Step3 evaluation workbook."""

from __future__ import annotations

import argparse
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.workbook.properties import CalcProperties

import build_independent_evaluation_template as radial


DEFAULT_OUTPUT = (Path(__file__).resolve().parent /
                  "标定评价表_Step1径向_Step2结果_Step3沿用E1_20261125.xlsx")
PARAMETERS = (
    ("陀螺偏置 X", "rad/s", 0.001),
    ("陀螺偏置 Y", "rad/s", 0.001),
    ("陀螺偏置 Z", "rad/s", 0.001),
    ("加速度偏置 X", "m/s²", 0.01),
    ("加速度偏置 Y", "m/s²", 0.01),
    ("加速度偏置 Z", "m/s²", 0.01),
    ("加速度尺度 X", "无量纲", 0.001),
    ("加速度尺度 Y", "无量纲", 0.001),
    ("加速度尺度 Z", "无量纲", 0.001),
)


def _section(ws, row: int, title: str, last_column: str) -> None:
    radial._banner(ws, f"A{row}:{last_column}{row}", title, radial.TEAL)


def _table_header(ws, row: int, headings: tuple[str, ...]) -> None:
    for column, heading in enumerate(headings, 1):
        cell = ws.cell(row, column, heading)
        cell.fill = PatternFill("solid", fgColor=radial.DARK)
        cell.font = Font(name=radial.FONT, size=10, bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 40


def _status_color(ws, area: str, anchor: str, values: tuple[str, ...]) -> None:
    for value in values:
        if value in ("异常", "需复核", "超限"):
            fill, color = "FCE9E7", radial.RED
        elif value in ("结果指标通过", "稳定"):
            fill, color = "E5F4EA", radial.GREEN
        else:
            fill, color = "FFF2D8", radial.AMBER
        ws.conditional_formatting.add(
            area,
            FormulaRule(formula=[f'{anchor}="{value}"'],
                        fill=PatternFill("solid", fgColor=fill),
                        font=Font(name=radial.FONT, bold=True, color=color)),
        )


def _step2_result_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("Step2_结果评价")
    ws.sheet_properties.tabColor = radial.GREEN
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    widths = {"A": 17, "B": 17, "C": 17, "D": 18, "E": 20, "F": 20,
              "G": 18, "H": 18, "I": 18, "J": 17, "K": 23, "L": 42}
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    radial._banner(ws, "A1:L1", "Step2｜标定结果评价与同设备结果对照",
                   radial.DARK, size=17, height=39)
    ws.merge_cells("A2:L2")
    ws["A2"] = ("仅填写 imu.yaml 与 imu_evaluation.json 的结果值。"
                "残差属于结果内部一致性；多次结果差异只提示稳定性，不等于独立物理精度。")
    ws["A2"].font = Font(name=radial.FONT, size=10, color=radial.DARK)
    ws["A2"].alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[2].height = 32
    for address, label in (("A3", "设备标识"), ("D3", "同一物理设备"),
                           ("F3", "单份结果"), ("I3", "跨结果一致性")):
        radial._label(ws[address], label)
    for area in ("B3:C3", "G3:H3", "J3:L3"):
        ws.merge_cells(area)
    for address in ("B3", "E3"):
        radial._input(ws[address])
    ws.row_dimensions[3].height = 31
    ws.merge_cells("A4:L4")
    ws["A4"] = ("结果 A/B/C 可来自同设备的不同运行；只有确认同一物理设备时，"
                "下方偏置和尺度差异才可比较。")
    ws["A4"].font = Font(name=radial.FONT, size=10, color=radial.DARK)
    ws["A4"].alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[4].height = 29
    _section(ws, 6, "结果内指标｜每一列为一份输出文件", "L")
    _table_header(ws, 7, (
        "结果", "重力 RMS m/s²", "重力最大残差 m/s²",
        "静止陀螺 RMS 最大轴 rad/s", "陀螺噪声密度 rad/s/√Hz",
        "加计噪声密度 m/s²/√Hz", "最大 |陀螺偏置| rad/s",
        "最大 |加计偏置| m/s²", "最大 |尺度-1|", "det(校正矩阵)",
        "结果指标判定", "结果文件 / 备注（可选）",
    ))
    limits = ("暂行上限", 0.01, 0.03, 0.01, 0.001, 0.01,
              0.01, 0.2, 0.05, ">0", None, None)
    for column, value in enumerate(limits, 1):
        cell = ws.cell(8, column, value)
        cell.fill = PatternFill("solid", fgColor="E7F2F2")
        cell.font = Font(name=radial.FONT, size=10, bold=True, color=radial.TEAL)
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[8].height = 27
    ws["B7"].comment = Comment("imu_evaluation.json: accelerometer_fit.gravity_rms_m_s2", "DataProcess")
    ws["C7"].comment = Comment("imu_evaluation.json: accelerometer_fit.gravity_max_m_s2", "DataProcess")
    ws["D7"].comment = Comment("imu_evaluation.json: max(static.gyro_rms_rad_s)", "DataProcess")
    ws["E7"].comment = Comment("imu_evaluation.json: allan.gyro.noise_density", "DataProcess")
    ws["F7"].comment = Comment("imu_evaluation.json: allan.accel.noise_density", "DataProcess")
    ws["J7"].comment = Comment("由 imu.yaml 的 accelerometer.correction_matrix 计算行列式。", "DataProcess")

    yes = DataValidation(type="list", formula1='"是,否"', allow_blank=True)
    nonnegative = DataValidation(type="decimal", operator="between", formula1="0",
                                 formula2="1000000", allow_blank=True)
    signed = DataValidation(type="decimal", operator="between", formula1="-1000000",
                            formula2="1000000", allow_blank=True)
    for validation in (yes, nonnegative, signed):
        validation.showErrorMessage = True
        ws.add_data_validation(validation)
    yes.add(ws["E3"])

    for index, label in enumerate(("结果 A", "结果 B", "结果 C")):
        row = 9 + index
        parameter_column = "CDE"[index]
        ws.cell(row, 1, label)
        ws.cell(row, 1).font = Font(name=radial.FONT, size=10, bold=True, color=radial.DARK)
        for column in (2, 3, 4, 5, 6, 10, 12):
            radial._input(ws.cell(row, column))
            if column != 12:
                nonnegative.add(ws.cell(row, column))
        for target, first, last, offset in ((7, 15, 17, 0),
                                            (8, 18, 20, 0),
                                            (9, 21, 23, 1)):
            addresses = [f"{parameter_column}{item}" for item in range(first, last + 1)]
            terms = ",".join(f"ABS({address}-{offset})" for address in addresses)
            ws.cell(row, target,
                    f'=IF(COUNT({parameter_column}{first}:{parameter_column}{last})<3,"",MAX({terms}))')
            ws.cell(row, target).number_format = "0.000000"
        ws.cell(row, 11, (
            f'=IF(COUNT(B{row}:J{row})<9,"待填",'
            f'IF(OR(B{row}<0,C{row}<0,D{row}<0,E{row}<0,F{row}<0,'
            f'G{row}<0,H{row}<0,I{row}<0,J{row}<=0,'
            + ",".join(f"{col}{row}>{col}$8" for col in "BCDEFGHI") +
            '),"异常","结果指标通过"))'))
        ws.cell(row, 11).font = Font(name=radial.FONT, size=10, bold=True, color=radial.DARK)
        ws.cell(row, 11).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[row].height = 32
    _status_color(ws, "K9:K11", "K9", ("结果指标通过", "异常"))

    _section(ws, 13, "参数对照｜仅同一物理设备的不同结果可比较", "L")
    _table_header(ws, 14, (
        "参数", "单位", "结果 A", "结果 B", "结果 C",
        "最大差", "暂行提醒线", "一致性提示", "说明", "", "", "",
    ))
    ws.merge_cells("I14:L14")
    for index, (name, unit, limit) in enumerate(PARAMETERS):
        row = 15 + index
        ws.cell(row, 1, name)
        ws.cell(row, 2, unit)
        ws.cell(row, 7, limit)
        ws.cell(row, 6, (
            '=IF(OR(COUNTIF($C$24:$E$24,"待填")>0,'
            'COUNTIF($C$24:$E$24,"异常")>0,'
            'COUNTIF($C$24:$E$24,"有效")<2),"",'
            f'MAX(IF(AND($C$24="有效",$D$24="有效"),ABS(C{row}-D{row}),0),'
            f'IF(AND($C$24="有效",$E$24="有效"),ABS(C{row}-E{row}),0),'
            f'IF(AND($D$24="有效",$E$24="有效"),ABS(D{row}-E{row}),0)))'))
        ws.cell(row, 8, (
            f'=IF($E$3="否","不可比较",'
            f'IF($E$3<>"是","待确认",'
            f'IF($B$3="","待设备号",'
            f'IF(COUNTIF($C$24:$E$24,"异常")>0,"需复核",'
            f'IF(COUNTIF($C$24:$E$24,"待填")>0,"待完整结果",'
            f'IF(COUNTIF($C$24:$E$24,"有效")<2,"待第二结果",'
            f'IF(F{row}<=G{row},"稳定","需复核")))))))'))
        for column in (3, 4, 5):
            radial._input(ws.cell(row, column), number_format="0.000000")
            signed.add(ws.cell(row, column))
        for column in (1, 2, 6, 7, 8):
            cell = ws.cell(row, column)
            cell.font = Font(name=radial.FONT, size=10, color=radial.DARK,
                             bold=column == 1)
            cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.merge_cells(start_row=row, start_column=9, end_row=row, end_column=12)
        ws.row_dimensions[row].height = 27
    ws["A24"] = "结果完整性"
    ws["A24"].font = Font(name=radial.FONT, size=10, bold=True, color=radial.DARK)
    for parameter_column, result_row in (("C", 9), ("D", 10), ("E", 11)):
        ws[f"{parameter_column}24"] = (
            f'=IF(COUNTA({parameter_column}15:{parameter_column}23,'
            f'B{result_row}:F{result_row},J{result_row},L{result_row})=0,"未填",'
            f'IF(AND(COUNT({parameter_column}15:{parameter_column}23)=9,'
            f'K{result_row}="结果指标通过"),"有效",'
            f'IF(K{result_row}="异常","异常","待填")))')
        ws[f"{parameter_column}24"].font = Font(
            name=radial.FONT, size=10, bold=True, color=radial.DARK)
        ws[f"{parameter_column}24"].alignment = Alignment(
            horizontal="center", vertical="center")
    ws.row_dimensions[24].height = 27
    _status_color(ws, "H15:H23", "H15", ("稳定", "需复核", "待完整结果", "待第二结果", "待设备号"))
    ws["G3"] = (
        '=IF(COUNTIF(C24:E24,"异常")>0,"异常",'
        'IF(COUNTIF(C24:E24,"待填")>0,"部分结果待填",'
        'IF(COUNTIF(C24:E24,"有效")>0,"已填结果通过（仅内部）","待填")))')
    ws["J3"] = (
        '=IF(E3="否","不可比较",'
        'IF(E3<>"是","待确认",'
        'IF(B3="","待设备号",'
        'IF(COUNTIF(C24:E24,"异常")>0,"需复核",'
        'IF(COUNTIF(C24:E24,"待填")>0,"待完整结果",'
        'IF(COUNTIF(C24:E24,"有效")<2,"待第二结果",'
        'IF(COUNTIF(H15:H23,"需复核")>0,"需复核",'
        'IF(COUNTIF(H15:H23,"稳定")=9,"稳定","待完整结果"))))))))')
    for address in ("G3", "J3"):
        ws[address].font = Font(name=radial.FONT, size=10, bold=True, color=radial.DARK)
        ws[address].fill = PatternFill("solid", fgColor=radial.INPUT)
        ws[address].alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row, note in (
        (25, "重力 RMS/最大残差是本次结果的内部残差；结果指标通过不能证明对独立数据准确。"),
        (26, "同设备多结果差异只提示参数稳定性；同一输入换求解设置也不算独立泛化。"),
        (27, "静态结果无法验证陀螺尺度和加速度交叉轴精度，这两项需要外部真值。"),
    ):
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=12)
        cell = ws.cell(row, 1, note)
        cell.font = Font(name=radial.FONT, size=10, color=radial.DARK)
        cell.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        ws.row_dimensions[row].height = 27
    ws.print_area = "A1:L27"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def _step3_existing_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("Step3_沿用E1")
    ws.sheet_properties.tabColor = radial.AMBER
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 90
    for column, width in {"A": 12, "B": 28, "C": 34, "D": 21,
                          "E": 28, "F": 18, "G": 52}.items():
        ws.column_dimensions[column].width = width
    radial._banner(ws, "A1:G1", "Step3｜沿用 E1 当前两项", radial.DARK,
                   size=17, height=39)
    ws.merge_cells("A2:G2")
    ws["A2"] = ("仅保留 E1 当前表中的两项评价对象；设备放行上限尚未统一，"
                "此页不自动给出整体合格结论。")
    ws["A2"].font = Font(name=radial.FONT, size=10, color=radial.DARK)
    ws["A2"].alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[2].height = 31
    _table_header(ws, 5, ("序号", "评价对象", "E1 当前口径", "待评结果",
                          "设备上限 / 依据", "人工结论", "备注"))
    for row, number, subject, criterion, example in (
        (6, 1, "双相机时间偏移差", "≤依据具体设备而定", "E1 原表参考：≤2 ms；原公式与文字不一致"),
        (7, 2, "相对 3 维位姿", "依据具体设备而定", "原表未给量化门槛和判定公式"),
    ):
        ws.cell(row, 1, number)
        ws.cell(row, 2, subject)
        ws.cell(row, 3, criterion)
        ws.cell(row, 7, example)
        for column in (4, 5, 6):
            radial._input(ws.cell(row, column))
        for column in (1, 2, 3, 7):
            cell = ws.cell(row, column)
            cell.font = Font(name=radial.FONT, size=10, color=radial.DARK,
                             bold=column == 2)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        ws.row_dimensions[row].height = 47
    ws.merge_cells("A9:G9")
    ws["A9"] = ("Step3 门槛须由设备标准确定后人工填写；未明确旋转、平移和时间偏移限值时，"
                "不能据此页宣布放行。")
    ws["A9"].font = Font(name=radial.FONT, size=10, color=radial.DARK)
    ws["A9"].alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[9].height = 31
    ws.print_area = "A1:G9"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def build(output: Path) -> None:
    wb = Workbook()
    wb.remove(wb.active)
    wb.calculation = CalcProperties(calcMode="auto", fullCalcOnLoad=True)
    radial._step1_sheet(wb, include_foa=True)
    _step2_result_sheet(wb)
    _step3_existing_sheet(wb)
    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

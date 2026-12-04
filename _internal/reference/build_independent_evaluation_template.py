"""Create a standalone Step1 radial and Step2 independent-validation workbook."""

from __future__ import annotations

import argparse
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference as ChartReference
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.workbook.properties import CalcProperties


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "标定独立评价表_Step1径向_Step2复测_20261125.xlsx"
FONT = "Microsoft YaHei"
DARK = "24323B"
TEAL = "126E77"
GREEN = "287D59"
AMBER = "B8751A"
RED = "B54343"
PALE = "F3F7F8"
INPUT = "FFF4D6"
BANDS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0))
DIRECTIONS = (
    ("左单目｜左图自投影", (0.6, 0.8, 1.0, 1.5, 2.0)),
    ("右单目｜右图自投影", (0.6, 0.8, 1.0, 1.5, 2.0)),
    ("左投右｜右图半径", (0.8, 1.0, 1.5, 2.0, 3.0)),
    ("右投左｜左图半径", (0.8, 1.0, 1.5, 2.0, 3.0)),
)
FACES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def _banner(ws, area: str, text: str, fill: str, *, size: int = 11,
            height: int = 29) -> None:
    ws.merge_cells(area)
    cell = ws[area.split(":")[0]]
    cell.value = text
    cell.fill = PatternFill("solid", fgColor=fill)
    cell.font = Font(name=FONT, size=size, bold=True, color="FFFFFF")
    cell.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[cell.row].height = height


def _label(cell, value: str) -> None:
    cell.value = value
    cell.font = Font(name=FONT, size=10, bold=True, color=DARK)
    cell.fill = PatternFill("solid", fgColor=PALE)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def _input(cell, *, number_format: str | None = None) -> None:
    cell.fill = PatternFill("solid", fgColor=INPUT)
    cell.font = Font(name=FONT, size=10, color=DARK)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    if number_format:
        cell.number_format = number_format


def _status_rules(ws, address: str, anchor: str) -> None:
    for value, fill, color in (
        ("合格", "E5F4EA", GREEN),
        ("超限", "FCE9E7", RED),
        ("不合格", "FCE9E7", RED),
        ("样本不足", "FFF2D8", AMBER),
        ("覆盖不足", "FFF2D8", AMBER),
    ):
        ws.conditional_formatting.add(
            address,
            FormulaRule(formula=[f'{anchor}="{value}"'],
                        fill=PatternFill("solid", fgColor=fill),
                        font=Font(name=FONT, bold=True, color=color)),
        )


def _step1_chart(ws, first: int, last: int, title: str, anchor: str,
                 *, mean_column: int = 4) -> None:
    chart = LineChart()
    chart.title = title
    chart.x_axis.title = "距画面中心半径区间 (px)"
    chart.y_axis.title = "平均重投影误差 (px)"
    chart.y_axis.scaling.min = 0
    chart.display_blanks = "gap"
    chart.legend.position = "b"
    chart.width = 22
    chart.height = 5.5
    for column, color in ((mean_column, TEAL), (mean_column + 1, AMBER)):
        chart.add_data(ChartReference(ws, min_col=column, min_row=first - 1,
                                      max_row=last), titles_from_data=True)
        series = chart.series[-1]
        series.graphicalProperties.line.solidFill = color
        series.marker.symbol = "circle"
        series.marker.size = 5
        series.marker.graphicalProperties.solidFill = color
        series.marker.graphicalProperties.line.solidFill = color
    chart.set_categories(ChartReference(ws, min_col=3, min_row=first, max_row=last))
    ws.add_chart(chart, anchor)


def _step1_sheet(wb: Workbook, *, include_foa: bool = False) -> None:
    ws = wb.create_sheet("Step1_径向评价")
    ws.sheet_properties.tabColor = TEAL
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    widths = ({"A": 14, "B": 15, "C": 22, "D": 20, "E": 18,
               "F": 18, "G": 16, "H": 16, "I": 18, "J": 28}
              if include_foa else
              {"A": 14, "B": 15, "C": 22, "D": 18, "E": 18,
               "F": 16, "G": 16, "H": 18, "I": 28})
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    last_column = "J" if include_foa else "I"
    _banner(ws, f"A1:{last_column}1", "Step1｜四方向径向重投影评价", DARK,
            size=17, height=39)
    ws.merge_cells(f"A2:{last_column}2")
    ws["A2"] = (
        "r 为角点到目标图像几何中心的像素距离；R 为中心到画角的半对角线。"
        "FOA 为同一带留出角点经目标相机 KB4 反投影后的离轴角范围（°）。"
        if include_foa else
        "r 为角点到目标图像几何中心的像素距离；R 为中心到画角的半对角线。"
        "交叉投影按目标图像计半径。"
    )
    ws["A2"].font = Font(name=FONT, size=10, color=DARK)
    ws["A2"].alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[2].height = 36 if include_foa else 29
    for address, label in (("A3", "设备号"), ("D3", "图像宽 px"),
                           ("F3", "图像高 px"), ("H3", "R px"),
                           ("A4", "总判定"), ("D4", "留出集独立"),
                           ("F4", "留出数据目录")):
        _label(ws[address], label)
    ws.merge_cells("B3:C3")
    ws.merge_cells("B4:C4")
    ws.merge_cells(f"G4:{last_column}4")
    for address in ("B3", "E3", "G3", "E4", "G4"):
        _input(ws[address])
    ws["I3"] = (
        '=IF(OR(E3="",G3=""),"",'
        'IF(OR(NOT(ISNUMBER(E3)),NOT(ISNUMBER(G3))),"",'
        'IF(AND(E3>0,G3>0,MOD(E3,1)=0,MOD(G3,1)=0),'
        'SQRT((E3/2)^2+(G3/2)^2),"")))')
    ws["I3"].number_format = "0.0"
    ws["I3"].font = Font(name=FONT, size=11, bold=True, color=TEAL)
    ws["I3"].alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[3].height = 29
    ws.row_dimensions[4].height = 29
    ws.merge_cells(f"A5:{last_column}5")
    ws["A5"] = ("各带须有≥64 个留出角点、≥5 个独立留出帧；均值上限为暂行工程标准。"
                "缺样本不能以零误差判合格。")
    ws["A5"].font = Font(name=FONT, size=10, color=DARK)
    ws["A5"].alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[5].height = 28

    yes = DataValidation(type="list", formula1='"是,否"', allow_blank=True)
    pixels = DataValidation(type="whole", operator="between", formula1="1",
                            formula2="20000", allow_blank=True)
    error = DataValidation(type="decimal", operator="between", formula1="0",
                           formula2="1000", allow_blank=True)
    count = DataValidation(type="whole", operator="between", formula1="0",
                           formula2="1000000000", allow_blank=True)
    for validation in (yes, pixels, error, count):
        validation.showErrorMessage = True
        ws.add_data_validation(validation)
    yes.add(ws["E4"])
    for address in ("E3", "G3"):
        pixels.add(ws[address])

    mean_column = 5 if include_foa else 4
    limit_column = mean_column + 1
    corner_column = mean_column + 2
    frame_column = mean_column + 3
    status_column = mean_column + 4
    notes_column = mean_column + 5
    corner_letter = "G" if include_foa else "F"
    frame_letter = "H" if include_foa else "G"
    mean_letter = "E" if include_foa else "D"
    limit_letter = "F" if include_foa else "E"
    status_letter = "I" if include_foa else "H"
    summary_letter = "J" if include_foa else "I"
    group_rows = []
    for group_index, (title, limits) in enumerate(DIRECTIONS):
        section = 6 + group_index * 20
        header = section + 1
        first = section + 2
        last = first + len(BANDS) - 1
        group_rows.append(section)
        _banner(ws, f"A{section}:{status_letter}{section}", title, TEAL)
        ws.cell(section, status_column + 1, (
            f'=IF(COUNTIF({status_letter}{first}:{status_letter}{last},"超限")+'
            f'COUNTIF({status_letter}{first}:{status_letter}{last},"输入错误")>0,"超限",'
            f'IF(COUNTIF({status_letter}{first}:{status_letter}{last},"样本不足")>0,"覆盖不足",'
            f'IF(COUNTIF({status_letter}{first}:{status_letter}{last},"待填")>0,"待填","合格")))'))
        ws.cell(section, status_column + 1).font = Font(
            name=FONT, size=11, bold=True, color=DARK)
        ws.cell(section, status_column + 1).fill = PatternFill("solid", fgColor=INPUT)
        ws.cell(section, status_column + 1).alignment = Alignment(
            horizontal="center", vertical="center")
        headings = (("半径带 r/R", "代表半径 r/R", "像素半径范围",
                     "FOA 范围（°）", "实测均值 px", "允许均值上限 px",
                     "留出角点数", "留出帧数", "判定", "备注")
                    if include_foa else
                    ("半径带 r/R", "代表半径 r/R", "像素半径范围",
                     "实测均值 px", "允许均值上限 px", "留出角点数",
                     "留出帧数", "判定", "备注"))
        for column, heading in enumerate(headings, 1):
            cell = ws.cell(header, column, heading)
            cell.fill = PatternFill("solid", fgColor=DARK)
            cell.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[header].height = 35
        ws.cell(header, mean_column).comment = Comment(
            "同一半径带内，按留出角点数对 10 px 分桶 mean_error_px 加权平均；"
            "没有原始角点时，不能从分桶 P95 合成 P95 或 RMS。", "DataProcess")
        ws.cell(header, frame_column).comment = Comment(
            "现行径向 JSON 不含每带独立帧数，须由角点对应的留出帧索引统计。", "DataProcess")
        if include_foa:
            target_camera = "cam0（左）" if group_index in (0, 3) else "cam1（右）"
            ws.cell(header, 4).comment = Comment(
                f"使用目标相机 {target_camera} 在 camera.yaml 中的 KB4 内参，"
                "对与误差统计相同的留出角点反解"
                " rho=theta*(1+k1*theta²+k2*theta⁴+k3*theta⁶+k4*theta⁸)；"
                "填该像素半径带内 theta 的最小值–最大值（°）。"
                "不能用 r/R 或图像尺寸代替。", "DataProcess")
        for index, (low, high) in enumerate(BANDS):
            row = first + index
            ws.cell(row, 1, f"{low:.0%}–{high:.0%}")
            ws.cell(row, 2, (low + high) / 2).number_format = "0%"
            ws.cell(row, 3, (
                f'=IF($I$3="","",TEXT($I$3*{low:.1f},"0")&"–"&'
                f'TEXT($I$3*{high:.1f},"0"))'))
            ws.cell(row, limit_column, limits[index]).number_format = "0.00"
            ws.cell(row, status_column, (
                f'=IF(OR({corner_letter}{row}="",{frame_letter}{row}=""),"待填",'
                f'IF(OR(NOT(ISNUMBER({corner_letter}{row})),'
                f'NOT(ISNUMBER({frame_letter}{row}))),"输入错误",'
                f'IF(OR(IFERROR(MOD({corner_letter}{row},1),1)<>0,'
                f'IFERROR(MOD({frame_letter}{row},1),1)<>0,'
                f'{corner_letter}{row}<0,{frame_letter}{row}<0),"输入错误",'
                f'IF(OR({corner_letter}{row}<64,{frame_letter}{row}<5),"样本不足",'
                f'IF({mean_letter}{row}="","待填",'
                f'IF(AND(ISNUMBER({mean_letter}{row}),'
                f'{mean_letter}{row}>=0,{mean_letter}{row}<={limit_letter}{row}),'
                '"合格","超限"))))))'))
            inputs = ((4, mean_column, corner_column, frame_column, notes_column)
                      if include_foa else
                      (mean_column, corner_column, frame_column, notes_column))
            for column in inputs:
                _input(ws.cell(row, column))
            for column in (1, 2, 3, limit_column, status_column):
                cell = ws.cell(row, column)
                cell.font = Font(name=FONT, size=10, color=DARK)
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if index % 2:
                    cell.fill = PatternFill("solid", fgColor="F7FAFA")
            ws.cell(row, mean_column).number_format = "0.000"
            ws.row_dimensions[row].height = 27
            error.add(ws.cell(row, mean_column))
            count.add(ws.cell(row, corner_column))
            count.add(ws.cell(row, frame_column))
        _status_rules(ws, f"{status_letter}{first}:{status_letter}{last}",
                      f"{status_letter}{first}")
        _step1_chart(ws, first, last, title, f"A{section + 8}",
                     mean_column=mean_column)

    statuses = [f"{summary_letter}{row}" for row in group_rows]
    def any_status(value: str) -> str:
        return "OR(" + ",".join(f'{cell}="{value}"' for cell in statuses) + ")"
    ws["B4"] = (
        '=IF(E4="否","非独立数据",'
        'IF(OR(B3="",E3="",G3="",G4="",E4<>"是"),"待填",'
        'IF(I3="","输入错误",'
        f'IF({any_status("超限")},"超限",'
        f'IF({any_status("覆盖不足")},"覆盖不足",'
        f'IF({any_status("待填")},"待填","合格"))))))')
    ws["B4"].font = Font(name=FONT, size=11, bold=True, color=DARK)
    ws["B4"].fill = PatternFill("solid", fgColor=INPUT)
    ws["B4"].alignment = Alignment(horizontal="center", vertical="center")
    _status_rules(ws, "B4", "B4")
    ws.print_area = f"A1:{last_column}85"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def _step2_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("Step2_独立复测")
    ws.sheet_properties.tabColor = GREEN
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 85
    widths = {"A": 14, "B": 14, "C": 14, "D": 19, "E": 18, "F": 22,
              "G": 18, "H": 21, "I": 17, "J": 25, "K": 30}
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    _banner(ws, "A1:K1", "Step2｜独立六面静止复测", DARK, size=17, height=39)
    ws.merge_cells("A2:K2")
    ws["A2"] = ("输入未参与 Step2 拟合的新六面静止数据。"
                "自由摆放只能验证重力模长和陀螺零率；完整轴向精度需要已知姿态夹具。")
    ws["A2"].font = Font(name=FONT, size=10, color=DARK)
    ws["A2"].alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[2].height = 32
    for address, label in (("A3", "设备号"), ("D3", "独立数据"),
                           ("F3", "已知姿态夹具"), ("H3", "总判定"),
                           ("A4", "新采集目录"), ("H4", "参考重力 g"),
                           ("J4", "温度范围"), ("A5", "imu.yaml 路径")):
        _label(ws[address], label)
    for area in ("B3:C3", "I3:K3", "B4:G4", "B5:K5"):
        ws.merge_cells(area)
    for address in ("B3", "E3", "G3", "B4", "I4", "K4", "B5"):
        _input(ws[address])
    ws["I4"].number_format = "0.00000"
    for row in (3, 4, 5):
        ws.row_dimensions[row].height = 29
    ws.merge_cells("A6:K6")
    ws["A6"] = ("逐样本计算 a'=M(a_raw-b_a)、ω'=ω_raw-b_g、e=||a'||-g；"
                "下表 D=|mean(e)|、E=RMS(e)、F=||mean(ω')||。")
    ws["A6"].font = Font(name=FONT, size=10, color=DARK)
    ws["A6"].alignment = Alignment(vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[6].height = 29
    headings = ("姿态", "时长 s", "样本数", "重力均值偏差 m/s²",
                "重力 RMS m/s²", "陀螺零率模长 rad/s", "夹具角误差 °",
                "夹具向量误差 m/s²", "夹具该面有效", "判定", "备注")
    for column, heading in enumerate(headings, 1):
        cell = ws.cell(7, column, heading)
        cell.fill = PatternFill("solid", fgColor=DARK)
        cell.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[7].height = 42
    ws["D7"].comment = Comment("e_i=||M(a_raw_i-b_a)||-g_ref；填 |mean(e_i)|。", "DataProcess")
    ws["E7"].comment = Comment("填 sqrt(mean(e_i²))，须由逐样本残差计算，不能用均值代替。", "DataProcess")
    ws["F7"].comment = Comment("填 ||mean(ω_raw_i-b_g)||，不是逐样本角速度模长均值。", "DataProcess")
    ws["G7"].comment = Comment("仅在已知姿态夹具中，将校正后平均加速度向量与期望 ±g·轴向比较。", "DataProcess")
    limits = ("放行线", 10, 200, 0.03, 0.05, 0.01, 1.0, 0.15, "是", None, None)
    for column, value in enumerate(limits, 1):
        cell = ws.cell(8, column, value)
        cell.fill = PatternFill("solid", fgColor="E7F2F2")
        cell.font = Font(name=FONT, size=10, bold=True, color=TEAL)
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[8].height = 27

    yes = DataValidation(type="list", formula1='"是,否"', allow_blank=True)
    positive = DataValidation(type="decimal", operator="between", formula1="0",
                              formula2="1000000", allow_blank=True)
    count = DataValidation(type="whole", operator="between", formula1="0",
                           formula2="1000000000", allow_blank=True)
    gravity = DataValidation(type="decimal", operator="between", formula1="9",
                             formula2="10", allow_blank=True)
    for validation in (yes, positive, count, gravity):
        validation.showErrorMessage = True
        ws.add_data_validation(validation)
    for address in ("E3", "G3"):
        yes.add(ws[address])
    gravity.add(ws["I4"])

    for index, face in enumerate(FACES):
        row = 9 + index
        ws.cell(row, 1, face)
        ws.cell(row, 1).font = Font(name=FONT, size=10, bold=True, color=DARK)
        ws.cell(row, 1).alignment = Alignment(horizontal="center", vertical="center")
        for column in (*range(2, 10), 11):
            _input(ws.cell(row, column))
        for column in (4, 5, 6, 7, 8):
            ws.cell(row, column).number_format = "0.0000"
        missing = (f'OR($B$3="",$B$4="",$B$5="",$I$4="",$G$3="",'
                   f'B{row}="",C{row}="",D{row}="",E{row}="",F{row}="")')
        invalid = (f'OR(NOT(ISNUMBER($I$4)),$I$4<9,$I$4>10,'
                   f'AND($G$3<>"是",$G$3<>"否"),'
                   f'NOT(ISNUMBER(B{row})),NOT(ISNUMBER(C{row})),'
                   f'NOT(ISNUMBER(D{row})),NOT(ISNUMBER(E{row})),'
                   f'NOT(ISNUMBER(F{row})),B{row}<0,C{row}<0,'
                   f'IFERROR(MOD(C{row},1),1)<>0,'
                   f'D{row}<0,E{row}<0,F{row}<0,D{row}>E{row})')
        basic_fail = (f'OR(B{row}<$B$8,C{row}<$C$8,D{row}>$D$8,'
                      f'E{row}>$E$8,F{row}>$F$8)')
        fixture_invalid = (f'OR(NOT(ISNUMBER(G{row})),NOT(ISNUMBER(H{row})),'
                           f'G{row}<0,H{row}<0)')
        ws.cell(row, 10, (
            '=IF($E$3="否","非独立数据",'
            f'IF({missing},"待填",'
            f'IF({invalid},"输入错误",'
            f'IF({basic_fail},"不合格",'
            f'IF($G$3="否","模长通过·轴向未验",'
            f'IF(OR(I{row}<>"是",G{row}="",H{row}=""),"轴向待验",'
            f'IF({fixture_invalid},"输入错误",'
            f'IF(AND(G{row}<=$G$8,H{row}<=$H$8),"合格","不合格"))))))))'))
        ws.cell(row, 10).font = Font(name=FONT, size=10, bold=True, color=DARK)
        ws.cell(row, 10).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[row].height = 31
        positive.add(ws.cell(row, 2))
        count.add(ws.cell(row, 3))
        for column in range(4, 9):
            positive.add(ws.cell(row, column))
        yes.add(ws.cell(row, 9))
    _status_rules(ws, "J9:J14", "J9")
    ws["I3"] = (
        '=IF(E3="否","非独立数据",'
        'IF(OR(B3="",B4="",B5="",I4="",E3<>"是",G3=""),"待填",'
        'IF(AND(G3<>"是",G3<>"否"),"输入错误",'
        'IF(COUNTIF(J9:J14,"不合格")+COUNTIF(J9:J14,"输入错误")>0,"不合格",'
        'IF(COUNTIF(J9:J14,"待填")+COUNTIF(J9:J14,"轴向待验")>0,"待验证",'
        'IF(COUNTIF(J9:J14,"模长通过·轴向未验")>0,'
        '"模长通过·轴向未验","合格"))))))')
    ws["I3"].font = Font(name=FONT, size=11, bold=True, color=DARK)
    ws["I3"].fill = PatternFill("solid", fgColor=INPUT)
    ws["I3"].alignment = Alignment(horizontal="center", vertical="center")
    _status_rules(ws, "I3", "I3")
    for row, text in (
        (16, "六面均通过才放行。夹具误差须将每面校正后的平均向量与已知期望方向比较。"),
        (17, "无夹具时只能确认重力模长和静止陀螺偏置；轴向/交叉轴精度仍未验证。"),
        (18, "静态数据不能验证陀螺比例因子；该项需要转台或独立角速度参考。"),
    ):
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=11)
        cell = ws.cell(row, 1, text)
        cell.font = Font(name=FONT, size=10, color=DARK)
        cell.alignment = Alignment(vertical="center", indent=1, wrap_text=True)
        ws.row_dimensions[row].height = 26
    ws.print_area = "A1:K18"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def build(output: Path) -> None:
    workbook = Workbook()
    workbook.remove(workbook.active)
    workbook.calculation = CalcProperties(calcMode="auto", fullCalcOnLoad=True)
    _step1_sheet(workbook)
    _step2_sheet(workbook)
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

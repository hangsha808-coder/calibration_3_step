"""Generate the concise production Step1-Step3 calibration SOP."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from build_three_step_algorithm_guide import replace_ms_gothic_fonts


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "当前三步标定SOP_12-7自适应方案_20261124.docx"
NAVY = "17324D"
TEAL = "177E89"
GRAY = "F2F4F5"
TEXT = "263238"
WHITE = "FFFFFF"


def font(run, size=9.5, bold=False, color=TEXT, latin="Arial"):
    run.font.name = latin
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    r_pr = run._element.get_or_add_rPr()
    fonts = r_pr.rFonts
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, fonts)
    fonts.set(qn("w:ascii"), latin)
    fonts.set(qn("w:hAnsi"), latin)
    fonts.set(qn("w:eastAsia"), "微软雅黑")
    return run


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    node = OxmlElement("w:shd")
    node.set(qn("w:fill"), fill)
    tc_pr.append(node)


def table(doc, headers, rows, widths):
    result = doc.add_table(rows=1, cols=len(headers))
    result.style = "Table Grid"
    result.alignment = WD_TABLE_ALIGNMENT.CENTER
    result.autofit = False
    for index, header in enumerate(headers):
        cell = result.rows[0].cells[index]
        cell.width = Cm(widths[index])
        shade(cell, NAVY)
        cell.text = ""
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        font(cell.paragraphs[0].add_run(header), 8.5, True, WHITE)
    result.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for row_index, values in enumerate(rows):
        row = result.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for index, value in enumerate(values):
            cell = row.cells[index]
            cell.width = Cm(widths[index])
            cell.text = ""
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)
            font(cell.paragraphs[0].add_run(str(value)), 8.5)
            if row_index % 2:
                shade(cell, GRAY)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return result


def paragraph(doc, text):
    p = doc.add_paragraph()
    font(p.add_run(text))
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    font(p.add_run(text))
    return p


def code(doc, lines):
    result = doc.add_table(rows=1, cols=1)
    cell = result.cell(0, 0)
    shade(cell, GRAY)
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    font(p.add_run("\n".join(lines)), 8.5, latin="Consolas")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def heading(doc, text, level):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.keep_with_next = True
    return p


def setup(doc):
    section = doc.sections[0]
    section.top_margin = Cm(1.7)
    section.bottom_margin = Cm(1.7)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.header_distance = Cm(0.8)
    section.footer_distance = Cm(0.8)
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(9.5)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.12
    for name, size, color in (("Title", 20, NAVY), ("Heading 1", 13, NAVY),
                              ("Heading 2", 10.5, TEAL)):
        style = doc.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        r_pr = style._element.get_or_add_rPr()
        if r_pr.rFonts is not None:
            r_pr.rFonts.set(qn("w:eastAsia"), "黑体")
            r_pr.rFonts.attrib.pop(qn("w:eastAsiaTheme"), None)
        style.paragraph_format.space_before = Pt(8)
        style.paragraph_format.space_after = Pt(4)
    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    font(header.add_run("DataProcess  |  三步标定 SOP"), 8, color="66747C")
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instruction, end])


def build():
    doc = Document()
    setup(doc)
    core = doc.core_properties
    core.title = "三步标定标准作业程序"
    core.subject = "双目相机、静态 IMU 与相机-IMU 联合标定"
    core.author = "DataProcess"
    core.comments = "V1.1; 2026-11-25; synchronized with production Step1-Step3 code."

    title = doc.add_paragraph(style="Title")
    font(title.add_run("三步标定标准作业程序"), 20, True, NAVY)
    paragraph(doc, "V1.1  |  2026-11-25  |  C:\\WorkData\\frame\\DataProcess\\standalone_steps")
    paragraph(doc, "Step1 和 Step2 可分别完成；两份评价均合格后，再执行 Step3。所有录制使用同一设备，保留原始分辨率和整数纳秒时间戳。")

    heading(doc, "流程与产物", 1)
    table(doc, ["步骤", "输入", "输出"], [
        ["Step1 双目", "左右视频、时间戳、AprilGrid 实测参数", "camera.yaml；camera_evaluation.json"],
        ["Step2 静态 IMU", "六面静置 IMU CSV", "imu.yaml；imu_evaluation.json"],
        ["Step3 相机-IMU", "Step1/2 合格产物、动态双目与 IMU", "calibration.yaml；step3_quality_report.json"],
    ], [3.1, 6.6, 7.3])

    heading(doc, "1. Step1：双目相机", 1)
    heading(doc, "采集与输入", 2)
    bullet(doc, "AprilGrid 覆盖画面九个位置、X/Y/Z 正负旋转和近/中/远距离；左右目保持足够共享 Tag。避免反光、模糊和角点截断。")
    bullet(doc, "核对 rows、cols、tag_size（米）、tag_spacing（净间隙/边长）、tag_border_bits 和 t36h11；多个录制组使用同一标定板。")
    code(doc, ["session/", "  cam0_000.mp4  cam1_000.mp4", "  cam0.csv      cam1.csv       # 必须含 timestamp_ns", "  manifest.json                 # 可选，建议含 device.serial"])
    paragraph(doc, "选择原始 session 文件夹。左右相机按时间戳最近邻配对，最大时差 2 ms；视频与 CSV 的帧数偏差不得超过 max(2, 视频帧数的 1%)。")

    heading(doc, "执行与算法", 2)
    paragraph(doc, "双击 step1_camera.bat，选择录制组、镜头类型并输入实测板参数。强畸变选 severe：原图先检出 Tag 并拟合参考 KB4，再把整块板映射到带留白的 900×900 正方形画布补检；新角点回到原图精修，5 px 几何门限后参与拟合。原生角点优先。")
    paragraph(doc, "首轮每 12 帧取 1 帧；任一相机或同步双目平衡后的训练容量不足 120 时，再补检每 7 帧序列中的新增帧。最终每目最多 120 训练视图、双目最多 120 帧对，多个录制组均衡取样。")
    code(doc, [r"..\envs\standalone_calibration\Scripts\python.exe step1_camera.py `",
               r"  --session C:\data\take1 --lens severe --tag-size 0.088 --tag-spacing 0.3"])

    heading(doc, "放行", 2)
    table(doc, ["审核对象", "合格条件"], [
        ["模型", "camera.yaml 为 pinhole + equidistant (KB4)，每目四个畸变系数；双目矩阵有效"],
        ["单目留出评价", "cam0、cam1 各 ≥64 个角点，RMS ≤3 px"],
        ["双目评价", "训练 ≥12 帧对、留出 ≥3 帧对；双向交叉投影各 ≥64 个角点，RMS ≤5 px"],
        ["审计", "camera_evaluation.json 记录实际抽帧、补采原因、各组配额与离群清理"],
    ], [4.0, 13.0])

    heading(doc, "2. Step2：静态 IMU", 1)
    heading(doc, "采集与执行", 2)
    paragraph(doc, "设备在六个轴向分别稳定静置，总合格静止时长至少 5 s。使用 imu_000.csv（后续分段为 imu_001.csv 等）；前七列依次为 timestamp_ns,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z，temperature_c 和 sequence 可选。加速度单位 m/s²，角速度单位 rad/s。")
    paragraph(doc, "双击 step2_imu.bat 并选择静态 session；也可运行：")
    code(doc, [r"..\envs\standalone_calibration\Scripts\python.exe step2_imu.py --session C:\data\static_session"])

    heading(doc, "放行", 2)
    table(doc, ["审核对象", "合格条件"], [
        ["静止数据", "角速度模长滑动均值 <0.015 rad/s；加速度模长滑动标准差 <0.025 m/s²；单段 ≥0.3 s；累计 ≥5 s"],
        ["姿态与重力", "覆盖 6 个面且无缺失；重力残差 RMS ≤0.02 m/s²、最大值 ≤0.05 m/s²"],
        ["参数与结论", "陀螺偏置、加速度计偏置和 3×3 校正矩阵完整；imu_evaluation.json 的 qualified=true"],
    ], [4.0, 13.0])

    heading(doc, "3. Step3：相机-IMU 联合标定", 1)
    heading(doc, "采集与执行", 2)
    paragraph(doc, "用同一标定板录制动态双目和 IMU；三路数据使用同一时间基准且至少重叠 5 s。相机分辨率必须与 Step1 参数一致，设备序列号一致。")
    code(doc, ["motion_session/", "  cam0_000.mp4  cam1_000.mp4", "  cam0.csv      cam1.csv", "  imu_000.csv"])
    paragraph(doc, "确认 dist/config.json 的 kalibr_service 可用。双击 step3_imu_camera.bat，依次选择 camera.yaml、imu.yaml 和动态 session；两份 evaluation JSON 必须与各自 YAML 同目录。")
    code(doc, [r"..\envs\standalone_calibration\Scripts\python.exe step3_imu_camera.py `",
               r"  --camera C:\data\step1\result\camera.yaml --imu C:\data\step2\result\imu.yaml `",
               r"  --session C:\data\motion_session"])
    paragraph(doc, "序列号为 B1SOL00P60726 加四位数字且双目均为 1360×1360 的 SOL 设备，服务端按 10 fps 抽样；其他设备按 max(30, ceil(实测帧率)) fps 提交。")

    heading(doc, "放行", 2)
    table(doc, ["审核对象", "合格条件"], [
        ["本地输入", "Step1 单目/双目留出门限及 Step2 qualified=true；视频、时间戳、序列号和分辨率检查通过"],
        ["云端质量", "cam0/cam1 重投影 Mean 各 ≤2 px；陀螺 Mean ≤0.01 rad/s；加速度 Mean ≤0.2 m/s²"],
        ["时间一致性", "左右相机 timeshift_cam_imu 差值 ≤0.005 s"],
        ["发布结果", "step3_quality_report.json 中 qualified=true；calibration.yaml 含每目 T_cam_imu、T_imu_cam 和 timeshift_cam_imu_s"],
    ], [4.0, 13.0])
    paragraph(doc, "验收失败时，候选参数保存在 calibration.rejected.<job_id>.yaml；排查 step3_quality_report.json 后重采或重算。云端原件在 result/cloud，本地输入和上传包在 result/local。")

    heading(doc, "验证记录的适用范围", 1)
    paragraph(doc, "2026-11-24 的 SOL/E A/B/C 训练、D 留出实验验证了 Step1 的 12→7 抽帧与 120 上限策略。整板 900×900 补检是之后替换的检测算法，该实验数字不能作为新算法的完整生产重跑结论。每次放行以本次生成的三份评价报告为准。")

    doc.save(OUTPUT)
    replace_ms_gothic_fonts(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()

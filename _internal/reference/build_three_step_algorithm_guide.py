"""Build a source-traceable algorithm guide for the current three-step calibration."""

from __future__ import annotations

import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import yaml
from lxml import etree
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "三步标定算法详解_公式与实测示例_20261126.docx"
S1 = ROOT / "experiment/results/device_review_baselines_20261125/SOL"
S2 = ROOT / "experiment/equipment1_2_20261120_run/imu_static/result"
S3 = ROOT / "experiment/results/step3_efficiency_validation_20261124/sol_0447/cloud"
INK = RGBColor(36, 50, 59)
TEAL = RGBColor(18, 110, 119)
MUTED = RGBColor(89, 106, 114)


def replace_ms_gothic_fonts(path: Path) -> None:
    """Resolve East Asian heading theme fonts to black type in the saved DOCX."""
    black = "\u9ed1\u4f53"
    gothic_names = ("MS Gothic", "\uff2d\uff33 \u30b4\u30b7\u30c3\u30af")
    east_asia = qn("w:eastAsia")
    east_asia_theme = qn("w:eastAsiaTheme")
    font_name = qn("w:name")
    major_font = "{http://schemas.openxmlformats.org/drawingml/2006/main}majorFont"
    theme_font = "{http://schemas.openxmlformats.org/drawingml/2006/main}font"
    fd, temp_name = tempfile.mkstemp(prefix="docx_font_", suffix=".docx", dir=path.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(temp_name, "w") as target:
            for member in source.infolist():
                data = source.read(member.filename)
                root = None
                changed = False
                if member.filename in ("word/styles.xml", "word/stylesWithEffects.xml") or (
                    member.filename.startswith("word/")
                    and not member.filename.startswith("word/theme/")
                    and member.filename.endswith(".xml")
                    and any(name.encode("utf-8") in data for name in gothic_names)
                ):
                    root = etree.fromstring(data)
                    for fonts in root.iter(qn("w:rFonts")):
                        if fonts.get(east_asia_theme) == "majorEastAsia":
                            fonts.set(east_asia, black)
                            del fonts.attrib[east_asia_theme]
                            changed = True
                        for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
                            key = qn(f"w:{attr}")
                            if fonts.get(key) in gothic_names:
                                fonts.set(key, black)
                                changed = True
                    if member.filename == "word/fontTable.xml":
                        for font in list(root):
                            if font.get(font_name) in gothic_names:
                                root.remove(font)
                                changed = True
                elif member.filename.startswith("word/theme/") and member.filename.endswith(".xml"):
                    root = etree.fromstring(data)
                    for group in root.iter(major_font):
                        for font in group.iter(theme_font):
                            if font.get("script") == "Jpan" and font.get("typeface") in gothic_names:
                                font.set("typeface", black)
                                changed = True
                if changed:
                    data = etree.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
                target.writestr(member, data)
        os.replace(temp_name, path)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def shade(cell, color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color)
    tc_pr.append(shd)


def keep(paragraph) -> None:
    paragraph.paragraph_format.keep_together = True


def add_field(paragraph, name: str) -> None:
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = name
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for node in (begin, instruction, separate, text, end):
        paragraph.add_run()._r.append(node)


def setup(doc: Document) -> None:
    sec = doc.sections[0]
    sec.top_margin = Cm(2.1)
    sec.bottom_margin = Cm(1.9)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)
    sec.header_distance = Cm(1.0)
    sec.footer_distance = Cm(1.0)
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal.font.size = Pt(10)
    normal.font.color.rgb = INK
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.22
    for style_name, size, color in (
        ("Title", 23, INK), ("Heading 1", 15, TEAL),
        ("Heading 2", 12, INK), ("Heading 3", 10.5, TEAL),
    ):
        style = styles[style_name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(13 if style_name != "Title" else 0)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.keep_with_next = True
    hp = sec.header.paragraphs[0]
    hp.text = "三步标定算法详解  |  当前 Standalone 实现"
    hp.style = normal
    hp.runs[0].font.size = Pt(8)
    hp.runs[0].font.color.rgb = MUTED
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = fp.add_run("2026-11-26  ·  第 ")
    run.font.size = Pt(8)
    add_field(fp, "PAGE")
    fp.add_run(" 页")


def p(doc: Document, text: str, *, bold: bool = False) -> None:
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = bold
    keep(para)


def flow(doc: Document, text: str) -> None:
    para = doc.add_paragraph()
    label = para.add_run("流程  ")
    label.bold = True
    label.font.color.rgb = TEAL
    para.add_run(text)
    keep(para)


def bullet(doc: Document, text: str) -> None:
    para = doc.add_paragraph(style="List Bullet")
    para.add_run(text)
    keep(para)


def eq(doc: Document, label: str, expression: str, meaning: str) -> None:
    para = doc.add_paragraph()
    para.paragraph_format.left_indent = Cm(0.35)
    para.paragraph_format.right_indent = Cm(0.25)
    para.paragraph_format.space_before = Pt(5)
    para.paragraph_format.space_after = Pt(6)
    r = para.add_run(f"{label}  {expression}")
    r.font.name = "Cambria Math"
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = TEAL
    para.add_run(f"\n{meaning}")
    keep(para)


def table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for i, title in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = title
        shade(cell, "24323B")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.font.size = Pt(9)
    for index, values in enumerate(rows):
        cells = t.add_row().cells
        for i, value in enumerate(values):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if index % 2:
                shade(cells[i], "F2F7F8")
            for para in cells[i].paragraphs:
                para.paragraph_format.space_after = Pt(2)
                for run in para.runs:
                    run.font.size = Pt(8.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def note(doc: Document, title: str, text: str) -> None:
    para = doc.add_paragraph()
    para.paragraph_format.left_indent = Cm(0.2)
    para.paragraph_format.space_before = Pt(5)
    r = para.add_run(f"{title}  ")
    r.bold = True
    r.font.color.rgb = TEAL
    para.add_run(text)
    keep(para)


def main() -> None:
    camera_eval = json.loads((S1 / "camera_evaluation.json").read_text(encoding="utf-8"))
    camera = yaml.safe_load((S1 / "camera.yaml").read_text(encoding="utf-8"))
    imu_eval = json.loads((S2 / "imu_evaluation.json").read_text(encoding="utf-8"))
    imu = yaml.safe_load((S2 / "imu.yaml").read_text(encoding="utf-8"))
    cloud = json.loads((S3 / "result.json").read_text(encoding="utf-8"))["calibration"]
    doc = Document()
    setup(doc)

    doc.add_heading("三步标定算法详解", 0)
    subtitle = doc.add_paragraph("公式、数据流与真实结果演示")
    subtitle.style = doc.styles["Subtitle"]
    p(doc, "适用实现：standalone_steps/step1_camera.py、step2_imu.py、step3_imu_camera.py；生成日期：2026-11-26。")
    note(doc, "阅读边界", "本文解释当前程序实际执行的求解与门控。文中的 Step1、Step2、Step3 实测例子来自三个不同结果目录，不能拼成一台设备的完整标定结论。机械臂回环和 LED 曝光是新增的独立质检方案，不是当前求解器内置算法。")
    p(doc, "阅读顺序：每一步先用文字说明实际怎么做，再给出计算公式和数据示例。只想了解流程时，可以先跳过公式。")
    table(doc, ["步骤", "先做什么", "再得到什么", "结果文件"], [
        ["Step1 双目相机", "从左右视频找标定板角点，并分出训练帧和测试帧", "求两目镜头参数和相互位置，再用测试帧检验", "camera.yaml、camera_evaluation.json"],
        ["Step2 IMU", "找出六个朝向的静止数据", "求陀螺零偏、加速度校正和噪声，再检查重力残差", "imu.yaml、imu_evaluation.json"],
        ["Step3 相机与 IMU", "锁定前两步结果，处理同步动态录制", "求相机相对 IMU 的位置和时间差，再审核残差", "calibration.yaml、step3_quality_report.json"],
    ])

    doc.add_heading("1  Step1：双目相机标定", level=1)
    doc.add_heading("1.1  输入、采样与训练/留出划分", level=2)
    flow(doc, "先读取每组的左右视频和时间戳，每 12 帧挑一帧做检测。程序按时间给左帧找最近的右帧；相差超过 2 毫秒的两帧不能组成双目样本。若可用于训练的左目、右目或双目样本不足 120，再从每 7 帧的序列中补入尚未处理的帧。每类训练样本最多使用 120 个，多组录制尽量等量取样。")
    eq(doc, "式 1", "j(i) = argmin_j |t_R,j - t_L,i|；|t_R,j(i) - t_L,i| ≤ 0.002 s", "i 为采样的左帧；右帧最近邻在容差内才构成同步双目对。")
    p(doc, "每段视频按自己的起始时间，每 20 秒划为一组。其中第 8 到第 12 秒留作测试；训练还会避开测试区间前后各约 0.8 秒，防止几乎相同的相邻帧同时出现在训练和测试中。这一步在求参数前完成，测试帧不会参与训练。")
    eq(doc, "式 2", "train: t mod 20 ∉ [7.2, 12.8)；holdout: t mod 20 ∈ [8, 12)", "来源：step1_pipeline.py 的 training_records / heldout_records。")
    p(doc, "然后在原图中找标定板。只有标签没有贴住画面边界、同一帧至少看到 8 个标签，而且这些角点覆盖的面积超过画面面积的 1.2%，这一帧才进入初次拟合。程序按实测的板尺寸、标签排列和方向，为每个角点找到板上的真实位置。")
    eq(doc, "式 3", "step = tag_size × (1 + tag_spacing)；X_tag = (col × step, row × step, 0)", "四角在该原点上加 tag_size 偏移；实际角序为左上、右上、右下、左下。")

    doc.add_heading("1.2  KB4 投影模型", level=2)
    flow(doc, "左右相机分别使用 KB4 鱼眼模型。它描述空间中的一个点经过镜头后落在图像的哪里：先确定这条视线偏离镜头正前方多少，再根据镜头畸变算出图上的距离，最后换成像素坐标。下面的公式列出具体计算；该模型不包含普通镜头模型里的切向畸变。")
    eq(doc, "式 4", "r = √(X²+Y²)；θ = atan2(r,Z)；θd = θ(1+k1θ²+k2θ⁴+k3θ⁶+k4θ⁸)", "当 r>0，x_d=(X/r)θd、y_d=(Y/r)θd；光轴附近按连续极限处理。")
    eq(doc, "式 5", "u = fx × x_d + cx；v = fy × y_d + cy", "残差 e_i = ||(u_i,v_i) - (u_obs,i,v_obs,i)||₂，单位 px。")
    intr = camera["camera"]["cam0"]["intrinsics"]
    k = camera["camera"]["cam0"]["distortion_coeffs"]
    theta = 0.5
    theta_d = theta * (1 + sum(k[i] * theta ** (2 * i + 2) for i in range(4)))
    u = intr[2] + intr[0] * theta_d
    note(doc, "实数演示（SOL 0499 cam0）", f"camera.yaml 给 fx={intr[0]:.6f} px、cx={intr[2]:.6f} px、k={tuple(round(x, 6) for x in k)}。取光轴右侧 θ=0.500000 rad 的示例射线，θd={theta_d:.6f}，u=cx+fx·θd={u:.3f} px。此射线是为演示公式构造，内参来自真实文件，并非原始角点观测。")

    doc.add_heading("1.3  整板逆投影补检", level=2)
    flow(doc, "强畸变模式先用原图里可靠的角点估计镜头和板的位置。每帧至少要有 4 个原图标签；程序反复检查这些标签，四角与预测位置相差过大的整张标签会被剔除。剩下不足 4 个标签时，这帧不再补检。条件满足后，程序把整块板拉正到 900×900 像素的正方形图像，在正视图中寻找原图漏掉的标签；原图检测结果始终优先。")
    eq(doc, "式 6", "s = 899 / max(W_board + 2m, H_board + 2m)；m = 0.38 × tag_size", "画布坐标 (q_x,q_y) 先映射到板平面，再用参考相机 K、D 和板位姿投回原图；cv2.remap 完成正视图取样。")
    tag_size = float(camera["board"]["tag_size"])
    spacing = float(camera["board"]["tag_spacing"])
    step = tag_size * (1 + spacing)
    width = (int(camera["board"]["cols"]) - 1) * step + tag_size
    margin = 0.38 * tag_size
    scale = 899 / (width + 2 * margin)
    note(doc, "几何演示", f"该 6×6 板的 tag_size={tag_size:.3f} m、tag_spacing={spacing:.1f}，中心步距={step:.4f} m；板宽={width:.4f} m，单侧留白={margin:.5f} m，900 像素画布的标称比例约 {scale:.1f} px/m。")
    p(doc, "补检出来的四个角会回到原图，再利用原图灰度细节调整位置。程序检查边界、标签尺寸、角点清晰度和四角整体偏差；整体偏差不超过 5 像素才接纳。这个数值只用于筛选补检候选，最终标定仍要用独立测试帧评价。")
    eq(doc, "式 7", "RMS_tag = √[(1/4) Σ_{j=1..4} ||p_refined,j - p_pred,j||₂²] ≤ 5 px", "每个 Tag 四角一起接纳或拒绝，避免用局部错误角点污染求解。")

    doc.add_heading("1.4  单目、双目优化与清理", level=2)
    flow(doc, "先让左相机和右相机各自根据看到的板角点，求镜头参数和每帧标定板的位置。然后锁定两只镜头的参数，只调整左右相机之间的位置关系及每帧板的位置。样本较多且已有可靠初值时，程序使用适合大量帧的稀疏优化；其他情况使用 OpenCV 鱼眼标定。双目优化会降低个别异常角点的影响。")
    eq(doc, "式 8", "min_{K,D,{T_i}} Σ_{i,j} ||π_KB4(T_i X_j; K,D) - z_ij||₂²", "单目目标的概念写法；实际优化路径见 stereo_method.py 的 fit_mono。")
    eq(doc, "式 9", "min_{T_10,{T_0i}} Σ_{i,j,c} ρ(||π_c(T_ci X_j) - z_cij||₂²)，T_1i=T_10 T_0i", "T_10 是 cam0→cam1；双目阶段 K、D 锁定，ρ 对应代码的 soft_l1。")
    p(doc, "初次拟合结束后，程序给每一帧或每一对同步帧算整体误差。误差明显高于大多数样本的整帧会被移除，然后再拟合一次。阈值至少为 2 像素，具体计算见下式。这里按整帧清理，不会只挑出容易拟合的单个角点。")
    eq(doc, "式 10", "MAD = median_i |RMS_i - median(RMS)|；L=max(2, median(RMS)+5.9304×MAD) px", "5.9304=4×1.4826。评价集另有固定参考模型门控，不能由被评模型改变样本集合。")

    doc.add_heading("1.5  留出评价与真实结果", level=2)
    flow(doc, "训练前留出的测试帧用于最后评价。程序先用固定的参考结果确定哪些完整帧对和标签可以评价，再让最终参数在同一批角点上接受四种检查：左目自己预测左目、右目自己预测右目、从左目的板位置预测右目、从右目的板位置预测左目。每次都比较预测位置与目标图像中实际检测到的角点，并报告角点数、平均误差、均方根误差、九十五分位误差等统计值。")
    eq(doc, "式 11", "mean = (1/N)Σ e_i；RMS = √[(1/N)Σ e_i²]；P95 = percentile₉₅({e_i})", "四项是对单个角点的二维欧氏距离 e_i 统计；均值不是 x/y 坐标差的平均，也没有额外人工权重。")
    rows = []
    for name, metric in (
        ("左目自投影", camera_eval["mono"]["cam0"]["heldout_px"]),
        ("右目自投影", camera_eval["mono"]["cam1"]["heldout_px"]),
        ("左姿态投右", camera_eval["stereo"]["heldout_cross_projection"]["cam0_pose_to_cam1_px"]),
        ("右姿态投左", camera_eval["stereo"]["heldout_cross_projection"]["cam1_pose_to_cam0_px"]),
    ):
        rows.append([name, str(metric["n"]), f"{metric['mean']:.4f}",
                     f"{metric['rms']:.4f}", f"{metric['p95']:.4f}"])
    table(doc, ["SOL 0499 留出项", "角点 n", "均值 px", "RMS px", "P95 px"], rows)
    p(doc, f"这组样例的图像尺寸为 {camera_eval['image_size'][0]}×{camera_eval['image_size'][1]} 像素。最初每 12 帧取一帧得到的样本不足 120，因此程序补入每 7 帧序列中尚未使用的帧。最终左目用 {camera_eval['mono']['cam0']['training_views']} 帧、右目用 {camera_eval['mono']['cam1']['training_views']} 帧、双目用 {camera_eval['stereo']['training_pairs']} 对同步帧训练，另有 {camera_eval['stereo']['heldout_pairs']} 对同步帧留作测试。")
    baseline = camera["stereo"]["baseline_m"]
    note(doc, "位姿实数演示", f"camera.yaml 的 T_cam1_cam0 平移约为 ({camera['stereo']['T_cam1_cam0'][0][3]:.6f}, {camera['stereo']['T_cam1_cam0'][1][3]:.6f}, {camera['stereo']['T_cam1_cam0'][2][3]:.6f}) m，基线范数为 {baseline:.6f} m；这只是解的几何量，不等同于基线真值误差。")
    eq(doc, "式 12", "r_img=||(u,v)-(W/2,H/2)||₂；ρ=√{[(u-cx)/fx]²+[(v-cy)/fy]²}；ρ=θ(1+k1θ²+k2θ⁴+k3θ⁶+k4θ⁸)；FOA=θ·180/π", "r_img 从画面几何中心量起；FOA 则用目标相机的 K、D 在已标定且单调的 θ 分支上求逆。无有效唯一解或超出模型标定域的角点不赋予 FOA。")
    note(doc, "FOA 复算", f"以上 cam0 示例的横轴光线给出 ρ={theta_d:.6f}；用该相机四个 KB4 系数反解，θ=0.500000 rad，FOA={math.degrees(theta):.3f}°。同一像素半径带的 FOA 可能随方位与相机参数变化，应逐点求角后汇总。")
    note(doc, "程序与质检口径", "进入 Step3 前，程序要求左右相机各自的测试误差不超过 3 像素、两个跨相机方向的测试误差不超过 5 像素，且每项至少有 64 个角点。这里使用的是均方根误差。独立质检表还会按离画面中心的距离和覆盖范围审核，需另行填写。")

    doc.add_heading("2  Step2：IMU 内参和噪声", level=1)
    doc.add_heading("2.1  静止段识别与陀螺零偏", level=2)
    flow(doc, "先把加速度计和陀螺仪的数据对齐到相同时间，再找设备确实静止的片段。程序会检查 0.10 秒内是否几乎没有转动、0.50 秒内的重力大小是否稳定，以及约 1 秒内的重力方向是否明显漂移。单段静止至少持续 0.3 秒，所有合格静止段合计至少 5 秒；具体转动和加速度波动阈值分别为 0.015 弧度每秒、0.025 米每二次方秒。")
    eq(doc, "式 13", "b_g = median_s[ mean_{i∈静止段 s}(ω_raw,i) ]；ω_corr=ω_raw-b_g", "每段先求轴向均值，再跨静止段取中位数，避免某一个不够静的片段主导偏置。")
    gb = imu["gyroscope"]["bias_rad_s"]
    note(doc, "实数演示", f"示例 imu.yaml 的陀螺零偏 b_g=({gb[0]:.7f}, {gb[1]:.7f}, {gb[2]:.7f}) rad/s；若某一原始采样为 (0,0,0.001) rad/s，校正后为 ({-gb[0]:.7f}, {-gb[1]:.7f}, {0.001-gb[2]:.7f}) rad/s。该原始采样是演示输入，不是样本文件中的一行。")

    doc.add_heading("2.2  六面加速度计拟合", level=2)
    flow(doc, "接着把静止片段按设备六个朝向分组，剔除明显异常的片段。程序调整三个方向的零点和读数比例，让校正后的静止读数尽量接近真实重力。六面数据只能可靠支持这六个量；它不能证明不同轴之间的串扰已经校准，因此输出的矩阵应理解为逐轴校正。")
    eq(doc, "式 14", "a_corr = diag(s_x,s_y,s_z) (a_raw-b_a)；r_i=||a_corr,i||₂-g_ref", "g_ref=9.80665 m/s²。对各静止方向拟合 b_a 与 s，使重力模长残差最小。")
    eq(doc, "式 15", "RMS_g=√[(1/M)Σ r_i²]；max_g=max_i |r_i|", "程序当前以清理后保留静止片段的残差做放行判定；它属于内部拟合残差，不能单独证明外部真值精度。")
    ab = imu["accelerometer"]["bias_m_s2"]
    scale_vec = imu["accelerometer"]["scale"]
    raw = (0.004, -0.003, 9.824)
    corrected = [(raw[i] - ab[i]) * scale_vec[i] for i in range(3)]
    norm = math.sqrt(sum(x * x for x in corrected))
    note(doc, "实数演示", f"示例 b_a=({ab[0]:.6f},{ab[1]:.6f},{ab[2]:.6f}) m/s²，s=({scale_vec[0]:.6f},{scale_vec[1]:.6f},{scale_vec[2]:.6f})。对演示原始向量 (0.004,-0.003,9.824) m/s²，a_corr=({corrected[0]:.6f},{corrected[1]:.6f},{corrected[2]:.6f})，||a_corr||={norm:.6f}，r={norm-9.80665:+.6f} m/s²。")
    accel = imu_eval["accelerometer_fit"]
    table(doc, ["示例输出字段", "实际值", "解释"], [
        ["静止窗口 / 累计", f"{imu_eval['static']['windows']} / {imu_eval['static']['seconds']:.1f} s", "运行报告中的静止段统计"],
        ["gravity RMS / max", f"{accel['gravity_rms_m_s2']:.6f} / {accel['gravity_max_m_s2']:.6f} m/s²", "内部重力模长残差"],
        ["六面模型设计秩", str(accel["design_rank"]), "秩 6；skew_observable=false"],
        ["qualified", str(imu_eval["qualified"]).lower(), "符合当前 Step2 程序放行门"],
    ])
    p(doc, "最后检查六个朝向是否齐全、陀螺零偏和加速度校正是否求出。各静止段的重力误差还要满足：均方根不超过 0.02 米每二次方秒，最大误差不超过 0.05 米每二次方秒。任一条件不满足，程序不会发布正式的 imu.yaml。")

    doc.add_heading("2.3  Allan 噪声参数与动态补充验证", level=2)
    flow(doc, "程序还会选最长的一段连续静止数据，观察读数在不同平均时间下怎样波动，以估计陀螺仪和加速度计的白噪声。使用的是 Allan 偏差法，具体计算见下式。静止时间不够长时，有些慢变化噪声无法估计，报告会留空或标为上界；空值不代表噪声为零。")
    eq(doc, "式 16", "θ_k=(1/m)Σ_{i=k..k+m-1}x_i；σ_A²(mΔt)=[1/(2(N-2m+1))]Σ_{k=0..N-2m}(θ_{k+m}-θ_k)²", "相邻的 m 样本簇由逐样本滑动均值构成，因此不同 k 的簇可以重叠。白噪声段约满足 σ_A(τ)∝τ^(-1/2)，1 s 处的系数用于 noise_density。")
    table(doc, ["噪声密度示例", "实际输出", "单位"], [
        ["陀螺", f"{imu_eval['allan']['gyro']['noise_density']:.9f}", "rad/s/√Hz"],
        ["加速度计", f"{imu_eval['allan']['accel']['noise_density']:.9f}", "m/s²/√Hz"],
    ])
    p(doc, "额外的机械臂检查这样做：把设备牢固装在机械臂末端，绕选定的一根轴正转三圈、反转三圈，每圈各转满一周。每圈开始和结束都停稳，并先用机械臂编码器确认确实回到原姿态。再把这一圈的陀螺读数累加成姿态变化，检查 IMU 自己算出的结束姿态是否也回到起点。")
    eq(doc, "式 17", "e_loop=2 acos(|q_start·q_end|)×180/π", "建议的质检暂行线：每圈机械臂编码器起止误差 ≤0.2°，每圈 IMU 姿态回环误差 ≤1.0°；汇总填六圈最大值。")
    note(doc, "可观测性限制", "仅一轴 360° 回环主要验证该轴相关的动态陀螺表现；起止重力相同不能证明偏航、所有轴或加计尺度正确。该机械臂方案目前仅在独立质检表中，未写入 step2_imu.py。")

    doc.add_heading("3  Step3：相机与 IMU 的空间和时间标定", level=1)
    doc.add_heading("3.1  上游锁定、变换链和时间约定", level=2)
    flow(doc, "Step3 先读取前两步的参数文件和评价文件，确认它们来自同一设备且已经通过输入检查。上传动态录制后，云端使用 Kalibr 联合分析图像和 IMU 数据。左右镜头参数以及两目之间的位置保持 Step1 的结果；这一步主要新增每只相机相对 IMU 的安装位置和时间差。")
    eq(doc, "式 18", "T_cam1_imu ≈ T_cam1_cam0 · T_cam0_imu", "T 是 4×4 齐次变换，左乘顺序与代码 validate_cloud_chain 一致；程序容差 atol=10^-3。")
    eq(doc, "式 19", "t_imu = t_camera + Δ_cam_imu", "Δ_cam_imu 是输出 timeshift_cam_imu_s 的符号约定；不要把其正号解释成相机时钟必然超前。")
    p(doc, "上传前，程序按录制记录处理已知的相机时钟修正。以后用 LED 核对时间差时，必须使用同一套时间基准；若时钟走速也被校正，就要逐帧换算时间，不能只加一个固定数。")
    p(doc, "云端求解时，会同时调整相机与 IMU 的安装关系、时间差和设备运动轨迹，让图像角点、陀螺仪和加速度计的预测都尽量贴近实测。下式只帮助理解这三类误差如何共同参与；各类误差的实际权重和内部迭代由 Kalibr 决定。")
    eq(doc, "式 20", "min_{T,Δ,trajectory} Σ ρ_c(e_reproj²) + Σ ρ_g(e_gyro²) + Σ ρ_a(e_accel²)", "概念目标，ρ 和归一化由 Kalibr 内部实现；本地程序核查结果是否与锁定的双目链一致。")

    doc.add_heading("3.2  当前程序质量门与实测演示", level=2)
    flow(doc, "云端返回结果后，本地程序先确认前两步锁定的相机参数没有被改变，再读取残差报告。它依次检查左目和右目的图像误差、陀螺误差、加速度计误差，以及两只相机求出的时间差是否一致。五项都在表中门限内，才发布正式的 calibration.yaml；否则只保留未通过的候选结果。")
    c0 = cloud["cam0"]["timeshift_cam_imu"]
    c1 = cloud["cam1"]["timeshift_cam_imu"]
    diff_ms = abs(c0 - c1) * 1000
    table(doc, ["SOL 0447 示例", "实际值", "当前代码门限"], [
        ["cam0 重投影均值", "0.898128 px", "≤2.0 px"],
        ["cam1 重投影均值", "0.869799 px", "≤2.0 px"],
        ["IMU 陀螺残差均值", "0.005657 rad/s", "≤0.01 rad/s"],
        ["IMU 加计残差均值", "0.041830 m/s²", "≤0.2 m/s²"],
        ["cam0 / cam1 时偏", f"{c0*1000:.6f} / {c1*1000:.6f} ms", f"两目差 ≤5 ms；实际差 {diff_ms:.6f} ms"],
    ])
    eq(doc, "式 21", f"|Δ_0-Δ_1| = |{c0*1000:.6f}-{c1*1000:.6f}| = {diff_ms:.6f} ms", "此检查只说明两路时偏结果彼此接近，不能单独证明每路对 IMU 的绝对时偏正确。")
    note(doc, "门限区分", "上述数值是当前程序放行门。旧操作 SOP 或独立质检 Excel 可能采用更严格的审核线（例如重投影均值 1 px）；两套口径必须分别记录，不能把程序通过写成外部质检通过。")

    doc.add_heading("3.3  LED 曝光独立核验", level=2)
    flow(doc, "要独立验证 Step3 算出的时间差，可让 LED 按不重复的节奏闪烁，并用与 IMU 同步的光电二极管记录灯真正亮起的时刻。两只相机同时拍灯，保持曝光和增益不变，避免灯的图像过亮而失真。至少录三段不同数据，并让每只相机拍到至少 50 次清楚的亮暗变化。")
    eq(doc, "式 22", "I_pred,i(Δ) = (1/T_exp,i)∫[t_cam,i+Δ−T_exp,i/2, t_cam,i+Δ+T_exp,i/2] L_diode(t) dt", "当相机时间戳定义为曝光中点时，按曝光窗积分预测亮度；若为曝光起点，窗口改为 [t_cam+Δ,t_cam+Δ+T_exp]。滚动快门须补 LED 所在行的读出延迟。")
    p(doc, "先依据二极管记录和每帧实际曝光时间，计算相机应看到的亮度；再独立调整时间差，找到预测亮度与图像中 LED 区域亮度最接近的位置。拟合时不能预先套用 Step3 的时间差。最后分别比较两只相机的独立测量与 Step3 结果，并检查两目差值和多段结果是否稳定。")
    eq(doc, "式 23", "d_c=|Δ_LED,c−Δ_Step3,c|；d_stereo=|(Δ_LED,0−Δ_LED,1)−(Δ_Step3,0−Δ_Step3,1)|", "质检表暂行要求：每目 d_c≤2 ms、d_stereo≤2 ms、95% CI 半宽≤1 ms，并检查三段一致/无可见漂移。")
    note(doc, "不可判定条件", "只有两路相机看到 LED，而 LED 实际出光没有进入 IMU 同钟时，只能检验两目相对时差，无法检验 cam-IMU 绝对时偏。LED 方案是新增的独立质检方案，不是 Step3 求解本身。")

    doc.add_heading("4  公式变量与数据来源", level=1)
    table(doc, ["符号", "定义", "单位"], [
        ["K, D", "相机内参矩阵及 KB4 四畸变系数", "px / 无量纲"],
        ["T_cam1_cam0", "cam0 到 cam1 的 4×4 双目相对位姿", "旋转无量纲；平移 m"],
        ["T_cam_imu", "IMU 到相机的 4×4 位姿", "旋转无量纲；平移 m"],
        ["b_g, b_a", "陀螺、加速度计偏置", "rad/s、m/s²"],
        ["Δ_cam_imu", "使相机时间映射到 IMU 时间的加性时偏", "s"],
        ["e_i", "预测角点与实测角点的二维距离", "px"],
    ])
    table(doc, ["用途", "可追溯来源"], [
        ["Step1 实现", "standalone_steps/step1_camera.py；step1_pipeline.py；stereo_method.py；full_board_recovery.py"],
        ["Step1 示例", "experiment/results/device_review_baselines_20261125/SOL/camera.yaml；camera_evaluation.json"],
        ["Step2 实现", "standalone_steps/step2_imu.py；dist/tools/calib/calibrate_imu.py"],
        ["Step2 示例", "experiment/equipment1_2_20261120_run/imu_static/result/imu.yaml；imu_evaluation.json"],
        ["Step3 实现", "standalone_steps/step3_imu_camera.py"],
        ["Step3 示例", "experiment/results/step3_efficiency_validation_20261124/sol_0447/cloud/result.json；results-imucam-datasession.txt"],
        ["独立质检", "standalone_steps/标定评价表_Step1径向_Step2结果_Step3沿用E1_20261125.xlsx"],
    ])
    p(doc, "复算提醒：示例中的小数显示做了舍入；判断门限时应使用原始 JSON/YAML 的完整精度。跨示例目录的数值仅用于展示算法，不能进行跨设备误差拼接或总体放行。")

    doc.core_properties.title = "三步标定算法详解：公式与实测示例"
    doc.core_properties.subject = "Step1 双目、Step2 IMU、Step3 相机-IMU"
    doc.core_properties.author = "DataProcess"
    doc.save(OUTPUT)
    replace_ms_gothic_fonts(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()

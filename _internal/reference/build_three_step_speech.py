"""Build a plain three-page spoken introduction to the three calibration files."""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


OUTPUT = Path(__file__).resolve().parent / "三步标定演讲稿_三页_20261126.docx"

PAGES = [
    (
        "第一份：详细操作文档",
        [
            "各位，今天介绍的三份文件分别回答三个问题：现场怎么做，参数怎样算出来，以及结果怎样验收。第一份是详细操作文档。它面向实际执行人员，把同一台设备的标定分成双目相机、惯性传感器、相机与惯性传感器联合标定三步。前两步可以分别完成，第三步必须使用同一设备已经检查通过的前两步结果。",
            "第一步先量准标定板，再录制左右镜头同时看到标定板的视频。采集时，板要覆盖画面中心和四周，既要有近、中、远距离，也要有向不同方向倾斜和旋转的姿态。边缘画面尤其重要，但板上的方形码必须清晰、四角可见。录完以后，核对左右视频、逐帧时间戳、设备号和图像尺寸。程序先在原图找角点；强畸变模式还会把整块板拉正成方形图像，补找原图漏掉的边缘角点，然后求出左右镜头参数及双目相对位置。",
            "第二步只用惯性传感器数据。把设备依次放成六个稳定朝向，每次换位后都留出足够长的静止时间。程序从静止片段计算陀螺仪零偏、加速度计校正和噪声，并检查六个朝向是否齐全。采集时最怕台面振动、手持晃动、温度明显变化和时间戳顺序错误；这些问题不能靠修改结果文件弥补。",
            "第三步重新录一组动态数据，让标定板持续出现在左右画面中，同时记录相机和惯性传感器。设备需要有多个方向、不同速度的转动和位移，单纯静止无法把安装位置和时间差求稳。程序先检查前两步结果及三路数据的时间重叠，再提交联合求解。返回后核对左右镜头参数没有被改变，查看新得到的相机安装关系和时间偏移。",
            "这份操作文档最后强调一个顺序：保存原始录制，确认本次运行确实产生了参数和评价文件，再进入独立质检。程序显示完成，只表示求解流程结束；设备能否放行，还要看第三份文件中的检验结果。",
        ],
    ),
    (
        "第二份：算法与实测示例",
        [
            "第二份文件解释，程序为什么能从这些录制中得到参数。它保留了公式和实测数据，但理解主线不需要先读公式。我们可以把算法看成三个连续动作：从原始数据找到可信观测，用这些观测拟合参数，再用没有参与拟合的数据检查结果。",
            "双目相机标定先按固定间隔取帧，配对时间足够接近的左右画面。样本不足时，程序再补取另一批帧。训练画面和测试画面在求参前按时间分开，避免把几乎相同的相邻帧同时放进两边。对强畸变镜头，原图检测建立初始位置后，程序把整板映射到九百乘九百的正视图；新角点还要投回原图精修和筛选。这个补检门槛只决定角点能否加入，不能当作最终标定精度。",
            "接着，左右镜头各自拟合鱼眼成像参数，再在这些参数固定的条件下求两目之间的位置关系。明显异常的整张画面会被剔除后重算。最终评价使用预先留出的画面，同时看四种误差：左目自身、右目自身、左目预测右目、右目预测左目。报告给出平均误差、均方根误差和较差的那部分角点所代表的九十五分位误差。还要沿着画面中心到边缘观察误差，才能看见外圈是否先开始偏移。",
            "惯性传感器算法先找稳定静止段，再求陀螺仪零偏和六面加速度校正，最后检查重力拟合残差及噪声。这里的残差说明这批静止数据拟合得怎样，不能单独证明动态旋转精度，所以质检文件另列机械臂回环。第三步锁定前两步参数，让图像和惯性测量共同约束相机安装关系及时间偏移；返回后再检查图像、陀螺仪和加速度计的残差。",
            "文中的实测数字用于展示每一步怎样代入和读数。三个步骤的示例来自不同结果目录，不能拼成同一台设备的一次完整放行结论。真正审核时，必须使用同一设备、同一次运行对应的原始文件、参数文件和评价报告。",
        ],
    ),
    (
        "第三份：质检与放行",
        [
            "第三份文件是独立质检表。它不重新求参数，而是要求我们拿到结果后回答：误差是否低于上限、画面覆盖是否充分、参数是否经得起外部验证。程序内置门槛只负责拦下明显不合格的结果；表格中的工程审核还需要另外填写和复核。",
            "第一步不能只看一个总体平均数。质检表把左目自身、右目自身、左目投向右目、右目投向左目分开，并把每种误差从画面中心到外缘分成五个半径带。每一带记录离轴角度、实际平均误差、允许上限和独立测试画面的样本数。这样能够指出是哪一路、哪个方向、从哪个距离开始变差。双目相对位置还要与独立测量或重复装夹结果比较，矩阵形式正确并不等于物理位置准确。",
            "第二步先审核六面覆盖、有效静止时间、重力残差和噪声，再看同一设备两次独立结果是否稳定。机械臂验证则把设备绕一个轴正转和反转，每个方向各三圈。每圈先由机械臂确认确实回到起点，再看惯性传感器积分出的姿态是否也闭合。这个实验能检验所选轴的动态表现，却不能据此宣布另外两轴和加速度计都准确。",
            "第三步分别审核左右图像误差、惯性残差、相机与惯性传感器的相对位置，以及两只相机算出的时间差。要独立证明时间偏移，可以让不规则闪烁的灯进入双目画面，并用与惯性传感器同钟的光电二极管记录灯实际亮起的时刻。再结合每帧曝光时间，分别求两只相机的时偏，与第三步结果比较。只有左右画面里的灯而没有同钟参考时，只能检验双目相对时差，不能证明相机到惯性传感器的绝对时偏。这个灯光方案目前写在文档和质检表里，尚未写进第三步自动求解代码。",
            "最后说明当前使用状态：质检表有七处公式引用错误，部分自动汇总结论暂不能直接作为放行依据。正式审核前，应修复这些引用，复核原始数值和每项判定，再由审核人给出最终结论。",
        ],
    ),
]


def set_font(run, name: str, size: float) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.rFonts
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for part in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{part}"), name)
        fonts.attrib.pop(qn(f"w:{part}Theme"), None)


def build() -> None:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.4)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = "仿宋"
    normal.font.size = Pt(12.5)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.35

    for index, (title, paragraphs) in enumerate(PAGES):
        heading = doc.add_paragraph()
        heading.paragraph_format.page_break_before = index > 0
        heading.paragraph_format.keep_with_next = True
        heading.paragraph_format.space_after = Pt(13)
        heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
        set_font(heading.add_run(title), "黑体", 16)

        for content in paragraphs:
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.first_line_indent = Cm(0.85)
            paragraph.paragraph_format.space_after = Pt(8)
            paragraph.paragraph_format.line_spacing = 1.35
            set_font(paragraph.add_run(content), "仿宋", 12.5)

    doc.core_properties.title = "三步标定演讲稿"
    doc.core_properties.subject = "详细操作、算法示例和独立质检"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()

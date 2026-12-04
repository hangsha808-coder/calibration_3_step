"""Generate the detailed operating SOP for the current three calibration steps."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Pt

from build_current_three_step_sop import (
    NAVY,
    font,
    heading,
    paragraph,
    setup,
    table,
    code,
)
from build_three_step_algorithm_guide import replace_ms_gothic_fonts


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "三步标定详细操作SOP_20261126.docx"


def numbered(doc: Document, text: str) -> None:
    item = doc.add_paragraph(style="List Number")
    item.paragraph_format.space_after = Pt(4)
    font(item.add_run(text))


def note(doc: Document, title: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    font(p.add_run(title + "  "), bold=True, color=NAVY)
    font(p.add_run(text))


def page_break(doc: Document) -> None:
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def overview(doc: Document) -> None:
    heading(doc, "综述", 1)
    heading(doc, "目的与适用范围", 2)
    paragraph(doc, "本文件说明同一台设备怎样完成三步标定。第一步用标定板求左右镜头各自的成像参数，以及两个镜头之间的位置关系；第二步用六个静止朝向求惯性传感器的零偏和加速度校正；第三步用新的动态录制求相机与惯性传感器之间的位置关系和时间差。每一步都要查看本次运行生成的结果，不能用过去实验的数值代替本次验收。")
    paragraph(doc, "第一步和第二步可以分别做。两步结果检查通过后，再用同一台设备的一组动态录制做第三步。")
    table(doc, ["步骤", "怎样启动", "需要准备", "运行成功后查看"], [
        ["Step1 左右镜头", "step1_camera.bat 或 step1_camera.py", "左右原视频、逐帧时间戳、标定板实测尺寸", "camera.yaml；camera_evaluation.json"],
        ["Step2 惯性传感器", "step2_imu.bat 或 step2_imu.py", "六个朝向的静止数据 imu_NNN.csv", "imu.yaml；imu_evaluation.json"],
        ["Step3 相机与惯性传感器", "step3_imu_camera.bat 或 step3_imu_camera.py", "前两步结果、新录制的动态双目视频和惯性数据", "calibration.yaml；step3_quality_report.json"],
    ], [2.5, 4.1, 5.3, 5.1])

    heading(doc, "运行环境与记录要求", 2)
    numbered(doc, "在 C:\\WorkData\\frame\\DataProcess\\standalone_steps 中启动程序。批处理文件会调用随项目准备的 Python 3.12。处理视频还需要能正常运行的 ffmpeg。")
    numbered(doc, "使用原始视频和原始导出数据。保留分辨率、帧顺序、整数纳秒时间戳和传感器单位；不要补造时间戳、重排数据行，也不要先把图像去畸变。")
    numbered(doc, "保存每次录制的原件，并记录设备序列号、标定板尺寸、录制文件夹、输出文件夹和执行日期。第一步若合用多组视频，各组必须来自同一设备、同一块板，并具有相同的图像尺寸。")
    numbered(doc, "程序会先挡住明显不合格的输入和结果。设备能否正式放行，还要填写独立质检表。机械臂回环和 LED 验证是额外的独立核验，不参与前三步参数求解。")
    note(doc, "名称说明", "文件名中的 cam0 指左目，cam1 指右目；IMU 指惯性传感器。结果文件保留程序使用的英文参数名，本文件在操作文字中尽量用中文解释。")

    heading(doc, "文件夹及时间基准", 2)
    code(doc, [
        "step1_session/     cam0_000.mp4  cam1_000.mp4  cam0.csv  cam1.csv",
        "step2_session/     imu_000.csv",
        "step3_session/     cam0_000.mp4  cam1_000.mp4  cam0.csv  cam1.csv  imu_000.csv",
        "                   manifest.json  # 建议三组都记录 device.serial",
    ])
    paragraph(doc, "左右视频也可以使用 rgb_left_camera、rgb_right_camera 成对命名。视频和惯性数据若分段，分段编号要连续。相机时间戳文件每行对应一帧，顺序与视频帧相同；惯性数据的前七列依次是时间戳、三个方向的加速度和三个方向的角速度。")
    paragraph(doc, "第一步只要求两路相机共用一个持续向前的纳秒时钟。第三步还要求相机与惯性数据至少有 5 秒共同录制时间。若采集软件曾修正时钟，先查清修正记录；比较时间偏移时必须使用同一种时间基准。")

    heading(doc, "总体放行顺序", 2)
    numbered(doc, "分别运行第一步和第二步，确认结果文件是本次运行生成的，并检查各自的参数文件和评价报告。")
    numbered(doc, "完成第一步和第二步的质检后，选用同一设备的这两套结果作为第三步输入。")
    numbered(doc, "运行第三步，查看质量报告是否通过，以及是否生成正式的 calibration.yaml。未通过的候选结果只用于排查问题。")
    numbered(doc, "把三次录制原件、参数文件、评价报告和质检表归档在同一设备的审核记录下，注明软件版本和时间基准。")


def step1(doc: Document) -> None:
    page_break(doc)
    heading(doc, "第一部分  Step1 双目相机标定", 1)
    heading(doc, "标定板与数据规划", 2)
    numbered(doc, "先量标定板：记录 Tag（板上的方形码）的行数、列数、黑色外框边长，以及相邻黑框之间的净空。核对边框位数和编码家族；当前正式检测只支持 t36h11。界面预填的 6 行、6 列、边长 0.088 米、间隔比例 0.3、边框 2 位仅供参考，必须以实物为准。")
    numbered(doc, "让板中心依次出现在画面的左上、上方、右上、左侧、中央、右侧、左下、下方和右下。每个位置都确认左右镜头能同时看见足够多的同一批 Tag，板的四角不要被画面截断。")
    numbered(doc, "在各位置分别做上下倾斜、左右转向和板面旋转。上下倾斜及左右转向都要拍到正、反两侧，总变化各至少 40°；板面旋转的总变化至少 60°。一次主要改变一个方向，避免所有角度总是一起变化。")
    numbered(doc, "先找出最近还能完整看见板、最远还能稳定识别的距离，再分近、中、远三档录制。九个画面位置、三种主要转动方向和三个距离档共有 81 种组合；每种组合建议留下至少 5 帧清晰的左右同步画面，最低不少于 3 帧。这里说的是采集覆盖，不是程序抽帧间隔。")
    numbered(doc, "保持曝光和焦点稳定，避开模糊、反光和突然变亮或变暗。保留能清楚定位四角的边缘 Tag。需要多段录制时，让不同段补足不同位置和角度，并始终使用同一台设备和同一块板。")
    note(doc, "最远距离怎样定", "先按 Tag 在画面中仍有足够像素的原则估计，再拿左右镜头实拍，选两目都能稳定识别的距离。不能因为偶尔识别到一个只有约 12 像素宽的远处 Tag，就把该距离当作可用上限。详细计算见 STEP1_CAMERA.md。")

    heading(doc, "整理并核验输入", 2)
    code(doc, [
        "take_01/",
        "  cam0_000.mp4  cam1_000.mp4   # 可有 _001、_002 等分段",
        "  cam0.csv      cam1.csv       # timestamp_ns 表头",
        "  manifest.json                 # 可选，建议含 device.serial 和 board",
    ])
    numbered(doc, "打开左右视频各看开头和结尾，核对左右顺序、板图案和设备。检查每段视频的图像宽高一致，两路视频一致；若合用多组视频，各组也要一致。")
    numbered(doc, "逐路检查时间戳文件：每帧对应一行，时间戳是严格递增的整数纳秒，至少有 20 行。文件行数与视频帧数的差不得超过 2 帧或视频帧数的 1%（取较大者）。程序按照文件行顺序配帧，不会按另一个帧编号列重新排序。")
    numbered(doc, "若有 manifest.json，核对其中的设备序列号和板尺寸。它们若与启动时输入的板尺寸冲突，程序会拒绝。尽量填写序列号，便于核对镜头先验是否属于这台设备，也便于追溯结果。")
    numbered(doc, "确定本次结果写到哪个文件夹。程序只会复用与输入完全匹配的检测缓存；视频或时间戳文件发生变化时会重新检测。")

    heading(doc, "图形界面执行", 2)
    numbered(doc, "双击 step1_camera.bat，选择第一组原始录制文件夹。若要合用其他录制，在“Add another group?”窗口选 Yes，逐组添加；加完后选 No。不要选 result 结果文件夹。")
    numbered(doc, "合用多组时，选择一个共同的结果文件夹；只用一组时，结果默认写在该组的 result 文件夹。")
    numbered(doc, "选择镜头畸变类型。severe 适合当前强畸变镜头：程序先在原图找 Tag，再把整块板转成 900×900 的正视图补找；normal 只在原图找。按本次镜头和任务要求选择。")
    numbered(doc, "在标定板窗口逐项核对行列数、Tag 大小、间隔和编码家族，再点 Start calibration。窗口即使自动读入了参数，也要和实物再核一次。")
    numbered(doc, "等待 Step1 complete。若报错，保留完整错误信息和本次的检测缓存；不要误用之前运行留下的 camera.yaml。")

    heading(doc, "命令行执行与参数", 2)
    code(doc, [
        'Set-Location "C:\\WorkData\\frame\\DataProcess\\standalone_steps"',
        '..\\envs\\standalone_calibration\\Scripts\\python.exe step1_camera.py `',
        '  --session "C:\\data\\take1" --session "C:\\data\\take2" `',
        '  --output "C:\\data\\step1_joint_result" --lens severe `',
        '  --tag-rows 6 --tag-cols 6 --tag-size 0.088 `',
        '  --tag-spacing 0.3 --tag-border-bits 2 --tag-family t36h11',
    ])
    paragraph(doc, "合用多组录制时必须用 --output 填写输出文件夹；只用一组时可以省略，结果默认写到该组的 result。--config 可一次写入录制目录、输出目录、镜头类型和板尺寸；--workers 控制同时检测几组。程序正常每隔 12 帧取一帧，若可用数据不足，会自动补取每隔 7 帧的一批，不需要手动改变抽帧设置。")
    paragraph(doc, "强畸变镜头可用 --inverse-prior-camera 指定已验证的同设备相机参数，帮助程序补找边缘 Tag；不指定时程序也可能自动找到同设备的旧参数。它只帮助检测和求解初值，最终参数仍由本次数据拟合并用留出数据评价。设备、板尺寸或图像分辨率不匹配时，程序会拒绝这个旧参数。")

    heading(doc, "运行阶段与输出核对", 2)
    table(doc, ["运行到哪一步", "需要核对什么"], [
        ["检查输入文件", "核对路径、设备号、板尺寸和分辨率。程序计算文件校验值时可能需要等待。"],
        ["在原图找 Tag", "程序先每隔 12 帧检测一帧。若左右单目或双目同步样本不足，会说明原因，再补取每隔 7 帧尚未处理的画面。"],
        ["补找边缘 Tag", "强畸变模式先估计镜头参数，再把整块板转为 900×900 的正视图。新找到的角点会投回原图，并经过 5 像素距离检查；同一个 Tag 优先保留原图检测结果。"],
        ["拟合左右镜头与双目", "各录制组提供尽量相同数量的训练画面。每个镜头最多用 120 张训练画面，双目最多用 120 对同步画面；明显异常的整张画面会剔除后重算。"],
        ["用未训练画面检验", "程序按每段视频的 20 秒时间块留出测试画面。测试角点由固定参考确定，不能因为最终模型在某个点上误差大就自行删除。"],
    ], [5.2, 11.8])
    code(doc, [
        "<output>/camera.yaml",
        "<output>/camera_evaluation.json",
        "<output>/detection_cache/*.json.gz",
    ])
    numbered(doc, "打开 camera.yaml：确认左右镜头各有原始图像尺寸、焦距、主点和四个畸变参数；两个镜头间的正反方向位置变换都有效，报告的基线距离与平移量一致。模型名称应是 pinhole 和 equidistant，这就是当前使用的 KB4 鱼眼模型。")
    numbered(doc, "打开 camera_evaluation.json：看清用了哪些录制、是否补取了每隔 7 帧的画面、各组用了多少样本、补找了多少边缘 Tag，以及删除了多少异常画面。")
    numbered(doc, "查看四项留出数据误差：左目自身、右目自身、左目投到右目、右目投到左目。每项都看角点数、平均值、均方根值和第 95 百分位值。第三步的输入检查要求：左右单目各至少 64 个角点且均方根误差不超过 3 像素；双目至少 12 对训练画面、3 对留出画面，两个投影方向各至少 64 个角点且均方根误差不超过 5 像素。")
    numbered(doc, "在独立质检表中，按角点离画面中心的距离填写这四项误差，并由本次镜头参数换算对应的离轴角度（FOA）。不能只用图像宽高直接估算角度。双目位置关系若尚无本设备的放行标准，应标记为待判。")

    heading(doc, "不通过时如何处理", 2)
    table(doc, ["现象", "优先检查与处理"], [
        ["视频/CSV 数量或时间戳错误", "核查原始解码帧、CSV 行顺序、分段编号和时间戳导出；中途错位应重新导出。"],
        ["同步对或角点不足", "补录两目共同可见的九位置、三轴、三距离样本；查看 fallback 和每组配额，不要重复增加同一姿态长视频。"],
        ["画面外圈或高误差角点过多", "检查板四角是否截断、运动模糊、反光、板尺寸及镜头旧参数；按留出画面中角点离中心的距离定位问题。"],
        ["强畸变补找结果大量被拒绝", "核查原图是否至少有 4 个可信 Tag、同设备鱼眼镜头旧参数是否正确，以及 5 像素候选检查和原图角点精修是否正常。"],
        ["设备/板不一致", "分开不同设备的数据；重新实测板参数。不能通过改序列号掩盖混用。"],
    ], [5.0, 12.0])


def step2(doc: Document) -> None:
    page_break(doc)
    heading(doc, "第二部分  Step2 静态 IMU 标定", 1)
    heading(doc, "六面静置数据准备", 2)
    numbered(doc, "将设备牢固放稳，依次让惯性传感器的正反三个轴朝向重力方向，共录六个朝向。换朝向时可以移动设备，但每次摆好后要有清楚的静止段；换位过程不算静止数据。")
    numbered(doc, "静止时尽量保持温度稳定，不要手握设备、拉扯线缆或让台面振动。程序至少需要六个朝向全部覆盖、合格静止时间累计 5 秒；为了稳妥估计噪声，建议每面录约 60 秒。")
    numbered(doc, "检查 imu_000.csv；若分段，后续文件依次编号。每行前七列是纳秒时间戳、三个方向的加速度和三个方向的角速度。时间戳必须严格递增；加速度单位为米每二次方秒，角速度单位为弧度每秒；至少要有 100 个有效样本。")
    code(doc, [
        "timestamp_ns,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z,temperature_c,sequence",
        "1794860499026575326,-9.069656653,0.381290088,-3.833039197,0.168311781,-0.041545313,0.210922358,25.1,0",
    ])
    note(doc, "文件格式", "惯性数据文件可以没有表头。合并所有分段后，时间戳仍须严格递增；重复时间戳会被拒绝。这一步不需要相机视频和相机时间戳文件，也不读取概览文件 imu.csv。")

    heading(doc, "执行与运行观察", 2)
    numbered(doc, "双击 step2_imu.bat，在弹出的文件夹窗口选择包含 imu_NNN.csv 的原始静止录制；不要选择 result 结果文件夹。也可以执行下面的命令。")
    code(doc, [
        'Set-Location "C:\\WorkData\\frame\\DataProcess\\standalone_steps"',
        '..\\envs\\standalone_calibration\\Scripts\\python.exe step2_imu.py `',
        '  --session "C:\\data\\imu_static"',
    ])
    numbered(doc, "程序先检查样本数量、时间戳和数据格式，再从中找静止段。判定静止的门槛是：角速度不超过 0.015 弧度每秒、加速度大小的波动不超过 0.025 米每二次方秒，且每段至少持续 0.3 秒。")
    numbered(doc, "观察报告是否确认六个朝向都采到了、加速度校正是否求解成功。程序会从静止数据求出陀螺仪零偏、加速度计偏置和三轴校正关系，并报告重力拟合误差、噪声估计和被排除的静止段。")
    numbered(doc, "结束后确认出现 Step2 complete，且本次 result 文件夹有 imu.yaml。运行失败时仍可能生成评价报告；未通过的结果或上次留下的旧文件都不能交给第三步。")

    heading(doc, "参数与结果审核", 2)
    code(doc, ["<session>/result/imu.yaml", "<session>/result/imu_evaluation.json"])
    numbered(doc, "打开 imu.yaml：核对设备号、陀螺仪零偏、加速度计偏置和三轴校正矩阵都有值；校正状态为成功，并记录了有效静止时长。矩阵必须有效，不能出现方向翻转。")
    numbered(doc, "打开 imu_evaluation.json：确认 qualified 为 true，六个朝向没有缺项，重力拟合的均方根误差不超过 0.02 米每二次方秒，最大误差不超过 0.05 米每二次方秒。把误差、静止时长和噪声值填入质检表；参数数值小不代表结果准确。")
    numbered(doc, "若做机械臂验证，把设备牢固装在机械臂上，沿同一个轴正向、反向各转至少 3 圈，每圈回到同一姿态。先用机械臂编码器确认确实回到起点，再用校正零偏后的陀螺数据计算转过的角度。当前质检表暂定机械臂回环误差最多 0.2°、惯性传感器回环误差最多 1.0°。这只验证所转的轴，不能代替全部三轴和加速度计检查。")
    note(doc, "结果范围", "静止标定只求陀螺零偏和加速度校正，不会给出相机与惯性传感器之间的位置关系，也不能单凭静止数据检验陀螺仪的比例和轴间串扰。")

    heading(doc, "不通过时如何处理", 2)
    table(doc, ["现象", "优先检查与处理"], [
        ["不足 100 样本或时间戳非递增", "检查 imu_NNN.csv 分段顺序、重复行和单位；重新导出而非手改时间戳。"],
        ["无足够静止窗", "缩小振动和线缆拉力，延长各面停留，静止期间勿触碰设备。"],
        ["六面缺失", "核对设备轴定义并补录缺失朝向；只拍几个近似姿态不足以解三轴校正。"],
        ["重力残差超门或矩阵异常", "核查传感器饱和、安装松动、温漂、轴顺序和单位，复测全套六面。"],
        ["机械臂回环不通过", "先确认编码器回到同一姿态、安装刚性、积分时间和转动轴，再判断 IMU 动态误差。"],
    ], [5.0, 12.0])


def step3(doc: Document) -> None:
    page_break(doc)
    heading(doc, "第三部分  Step3 相机与 IMU 联合标定", 1)
    heading(doc, "执行前核对", 2)
    numbered(doc, "准备同一台设备的两套已通过检查的结果：第一步的 camera.yaml 及同目录的 camera_evaluation.json，第二步的 imu.yaml 及同目录的 imu_evaluation.json。文件必须成套来自各自同一次运行，不要把参数和另一轮的评价报告混用。")
    numbered(doc, "核对相机参数与动态视频的图像尺寸完全一致，镜头模型为 pinhole 加 equidistant，左右镜头间的位置关系有效。第二步的加速度校正和静止数据也必须有效。")
    numbered(doc, "另录一组动态数据，包含左右原始视频、两路逐帧时间戳和惯性数据，仍使用同一块标定板。让板在左右画面里持续可见，缓慢到中速地向多个方向转动和移动设备；只拍静止画面不足以求相机和惯性传感器之间的关系与时间差。")
    numbered(doc, "确认三路数据至少有 5 秒共同录制时间，并查看 manifest.json 中设备号和相机时钟修正记录。5 秒只是程序允许启动的最低要求，实际录制应有更长、更丰富的有效运动。")
    numbered(doc, "检查 C:\\WorkData\\frame\\DataProcess\\dist\\config.json 中的计算服务地址是否可连接。第三步需要网络和服务端；若视频有多个分段或末尾需裁齐，还需要 ffmpeg。")

    heading(doc, "选择文件并运行", 2)
    numbered(doc, "双击 step3_imu_camera.bat。依次选择第一步的 camera.yaml、第二步的 imu.yaml、这次动态录制的文件夹。程序会先检查前两步报告是否通过、录制文件格式是否正确、三路时间是否相交。")
    numbered(doc, "本地检查通过后，界面会显示 Upload 和 Calculation 两条进度。Upload 表示正在上传数据，Calculation 表示服务端正在计算。等待 Step3 complete，并记录结果文件夹和任务编号。")
    numbered(doc, "需要用命令行时执行下面的命令。可选的 --pose-prior 和 --camera-timestamp-correction-s 只能在同设备旧参数及时间修正都已核实后使用；常规运行无需填写。")
    code(doc, [
        'Set-Location "C:\\WorkData\\frame\\DataProcess\\standalone_steps"',
        '..\\envs\\standalone_calibration\\Scripts\\python.exe step3_imu_camera.py `',
        '  --camera "C:\\data\\step1\\result\\camera.yaml" `',
        '  --imu "C:\\data\\step2\\result\\imu.yaml" `',
        '  --session "C:\\data\\motion"',
    ])
    paragraph(doc, "对已验证的 1360×1360 SOL 设备，且序列号符合 B1SOL00P60726 后接四位数字的格式，程序以每秒 10 帧提交服务端；其他设备按实测帧率向上取整，且至少每秒 30 帧提交。这只改变上传时的取帧数量，不改变原视频尺寸或前两步参数。")

    heading(doc, "本地预处理与服务端结果", 2)
    table(doc, ["运行到哪一步", "需要核对什么"], [
        ["确认输入", "程序复制前两步的参数和评价报告到本次 result/local，并检查设备号、图像尺寸和前两步质量。"],
        ["整理录制数据", "程序准备左右视频、逐帧时间戳和惯性数据。只有很小的差异确实发生在视频末尾，才允许无重编码裁掉多余尾帧。"],
        ["上传任务", "程序生成服务端需要的相机和惯性配置以及数据包；submission.json 记录任务编号、上传帧数和取帧方式。"],
        ["检查服务端结果", "程序下载服务端产物，并确认前两步锁定的镜头参数和左右镜头位置关系没有被改动，再读取相机到惯性传感器的位置和时间差。"],
        ["判定质量", "程序从服务端结果读取图像投影误差、角速度误差和加速度误差，写入质量报告；全部通过后才生成正式的 calibration.yaml。"],
    ], [4.3, 12.7])
    paragraph(doc, "视频帧数与时间戳行数最多只允许相差 3 帧或较短一路帧数的 0.1%（取较大者），而且差异必须确实发生在尾部。若中途丢帧使图像与时间戳错位，应重新导出原始录制，裁尾无法修复。")

    heading(doc, "成果核验与时间偏移", 2)
    code(doc, [
        "motion/result/local/       # 参数副本、prepared、提交 ZIP、submission.json",
        "motion/result/cloud/<job_key>/  # 云端原始产物",
        "motion/result/step3_quality_report.json",
        "motion/result/calibration.yaml   # 质量门全部通过后生成",
    ])
    numbered(doc, "打开 step3_quality_report.json，确认 qualified 为 true。程序要求左右图像的平均重投影误差各不超过 2 像素、陀螺仪平均误差不超过 0.01 弧度每秒、加速度平均误差不超过 0.2 米每二次方秒、左右镜头求出的时间偏移相差不超过 0.005 秒。报告缺少任何一项也不能通过。")
    numbered(doc, "打开 calibration.yaml：确认第一步的板信息、左右镜头参数和双目位置关系都保留，第二步的惯性参数也保留；新增加的是每个镜头相对惯性传感器的位置关系和时间偏移。双目锁定标记应为 true。时间偏移的含义是：相机时间加上这个值，得到对应的惯性传感器时间。")
    numbered(doc, "如果采集时给时间戳加过固定修正，审核时也要在同一种时间基准下比较。若采集软件还校正过时钟快慢，原始录制的时间偏移会随时间变化，不能拿单个常数直接对比。此时核对报告中的参数来源和原录制时间域说明。")
    numbered(doc, "若做 LED 曝光验证，用与惯性传感器共用时钟的光电二极管记录 LED 真正点亮的时间，同时记录相机每帧的曝光起止时间。比较左右画面中 LED 区域的亮度变化，分别求两路相机的时间差，再与第三步结果比较。若只有左右图像看见 LED，没有与惯性传感器共用时钟的参考，则只能检查两路相机之间的相对时间差。")

    heading(doc, "失败处理与记录归档", 2)
    table(doc, ["失败位置", "处理"], [
        ["输入检查失败", "核对前两步四份文件是否各自成套，设备号和图像尺寸是否一致，三路数据是否至少有 5 秒共同录制时间。"],
        ["打包或上传失败", "检查 ffmpeg、末尾帧数差、网络和计算服务地址；再看 submission.json 与 server_status.json 记录。"],
        ["服务端结果改变了旧参数", "检查提交的相机配置、锁定设置和设备号。不要直接发布这个服务端候选结果。"],
        ["质量检查未通过", "查看 step3_quality_report.json 中具体失败项。程序会把候选保存为带 rejected 标记的文件，不能当正式结果；补录有针对性的运动画面或修正时钟后重跑。"],
        ["LED 验证未通过", "先查光电二极管是否与惯性传感器同钟、曝光时间戳代表哪个时刻、逐行曝光延迟、时钟修正和 LED 画面是否过亮饱和，再判断第三步时间差。"],
    ], [5.0, 12.0])
    paragraph(doc, "归档时保留三次录制原件、前两步各自的参数和评价报告、第三步的正式参数和质量报告、上传任务记录及本次质检表。独立验证使用的标准应注明是设备正式标准还是暂行标准，并写明版本。")


def build(output: Path = OUTPUT) -> None:
    doc = Document()
    setup(doc)
    doc.core_properties.title = "三步标定详细操作SOP"
    doc.core_properties.subject = "双目、IMU 与相机-IMU 标定操作"
    doc.core_properties.author = "DataProcess"
    doc.core_properties.comments = "2026-11-26; checked against standalone_steps production scripts."
    title = doc.add_paragraph(style="Title")
    font(title.add_run("三步标定详细操作SOP"), 20, True, NAVY)
    paragraph(doc, "版本 2026-11-26  |  对应 standalone_steps 当前 Step1–Step3 生产入口")
    paragraph(doc, "本文件按实际操作顺序说明准备、运行、检查和问题处理。算法公式和实测计算见《三步标定算法详解_公式与实测示例_20261126》；结果放行填写独立质检表。")
    overview(doc)
    step1(doc)
    step2(doc)
    step3(doc)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    replace_ms_gothic_fonts(output)
    print(output.resolve())


if __name__ == "__main__":
    build()

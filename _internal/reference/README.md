# 三步标定脚本

直接双击 `step1_camera.bat`、`step2_imu.bat`、`step3_imu_camera.bat`。脚本使用 `../envs/standalone_calibration` 中的 Python 3.12 环境。三步使用 SOL 原始文件夹，所需文件分别列在下文；相机保持原始分辨率和原始纳秒时间戳。

## Step1

当前正式的多视频组 Step1 方案、门限定义、配置文件和命令行示例见
[`STEP1_CAMERA.md`](STEP1_CAMERA.md)。

依次选择录制文件夹、畸变类型、AprilGrid 实测尺寸。普通模式采用 `双目标定代码_仅前两段_20261116` 的原图 AprilTag 检测、KB4 单目内参拟合和固定内参双目优化方法。强畸变模式先做相同原图检测和初步拟合，再把整块标定板平面映射到一幅带留白的 `900 x 900` 正方形图像中补检缺失 Tag，随后将候选投回原始像素精修；最终内外参使用新增观测重新拟合。训练和验证按原算法的 20 秒时间块留出。

当前生产计算策略先按 `stride=12` 检测，并检查各录制组平衡后可用于训练的数据容量。如果 cam0、cam1 或双目帧对任一项不足 120，则保留首轮结果，再补充检测 `stride=7` 中尚未处理的帧。单目每个相机最多使用 120 个训练视图，双目最多使用 120 个训练帧对。`camera_evaluation.json` 会记录是否触发补采、触发原因及补采前后的可用数量；Step2 和 Step3 的计算流程不受影响。

所选文件夹的 `result/camera.yaml` 含双目内外参和板尺寸；`result/camera_evaluation.json` 分别含 cam0、cam1 单目重投影误差及两个方向的双目交叉投影误差，含 RMS、均值、中值、P95。

### Step1 输入格式

选择一个 SOL 原始录制文件夹，不要选择 `result` 子文件夹。相机输入必须放在该文件夹顶层：

```text
session_xxx/
  cam0_000.mp4        # cam0，设备朝前方向的左目
  cam1_000.mp4        # cam1，设备朝前方向的右目
  cam0.csv            # cam0 每个解码帧的时间戳
  cam1.csv            # cam1 每个解码帧的时间戳
  manifest.json       # 可选；若保存了 board，则弹窗填写值必须与其一致
```

分段视频可继续命名为 `cam0_001.mp4`、`cam1_001.mp4` 等，编号为三位数字；同一相机的各段分辨率必须相同。CSV 必须有表头 `timestamp_ns`，标准 SOL 格式示例如下：

```csv
frame_index,segment,timestamp_ns,offset,length,keyframe
0,0,1794860499019050000,179872,73538,1
1,0,1794860499052381000,253410,18727,0
```

每一行按顺序对应视频解码的一帧，跨分段继续顺序排列；脚本以行顺序配帧，使用 `timestamp_ns`，不以 `frame_index` 重排。时间戳必须是严格递增的整数纳秒，至少 20 行；视频可解码，视频帧数和 CSV 行数之差不得超过 `max(2, 视频帧数的 1%)`。左右目无需完全相同的帧数，但共同标定帧按时间戳最近邻匹配，差值不超过 2 ms。图像不会缩小或预先去畸变。

第三个弹窗填写实际 AprilGrid：行数 `rows`、列数 `cols`、黑色 Tag 外边长 `tag_size`（米）、相邻黑框净间隙与边长之比 `tag_spacing`、黑边码元数 `tag_border_bits`、Tag 家族 `tag_family`。当前检测器仅支持 `t36h11`；`0.088 m`、`0.3`、`2` 只是默认填写值，必须按实物核对。`manifest.json` 若含 `device.serial`，结果 YAML 会记录该序列号。

`camera.yaml` 的关键路径为 `schema_version: 1`、`board`、`camera.cam0`、`camera.cam1`、`stereo`。`camera.cam0.T_cn_cnm1` 是单位阵，`camera.cam1.T_cn_cnm1` 和 `stereo.T_cam1_cam0` 表示 **cam0 坐标系到 cam1 坐标系**；`stereo.T_cam0_cam1` 是其逆。`camera_evaluation.json` 的 `mono.cam0/cam1.heldout_px` 是各自单目留出误差；`stereo.heldout_cross_projection.cam0_pose_to_cam1_px` 与 `cam1_pose_to_cam0_px` 才是双向双目交叉投影误差。各统计中的 `rms`、`mean`、`median`、`p95` 单位均为原图像素。

## Step2

选择静态 IMU 录制文件夹。静止判据为角速度低于 0.015 rad/s、加速度模长变化低于 0.025 m/s²、单个静止段至少 0.3 秒；至少需要 5 秒合格静止数据，并须成功拟合加速度计。输出 `result/imu.yaml` 和 `result/imu_evaluation.json`。不合格时保留评价文件，不发布有效参数。

### Step2 输入格式

选择包含 `imu_000.csv` 的 SOL 原始录制文件夹；多个文件使用 `imu_001.csv` 等三位编号。Step2 不要求视频或相机 CSV，也不使用概览文件 `imu.csv`。标准数据每行依次为以下九列，不要求表头：

```text
timestamp_ns,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z,temperature_c,sequence
1794860499026575326,-9.069656653,0.381290088,-3.833039197,0.168311781,-0.041545313,0.210922358,25.1,0
```

`timestamp_ns` 为整数纳秒；加速度单位 `m/s²`，角速度单位 `rad/s`。前七列必须存在且数值有限，所有分段合并后时间戳严格递增，总计至少 100 条采样。建议保留标准九列，避免轴顺序或单位被误解。记录时须在多个方向静置，累积至少 5 秒合格静止数据，并覆盖足够姿态使加速度计偏置和校正矩阵可求解；长时间连续静置有利于 Allan 噪声估计。

`result/imu.yaml` 必须是 `schema_version: 2`，包含 `gyroscope.bias_rad_s` 三维向量、`accelerometer.bias_m_s2` 三维向量、`accelerometer.correction_matrix` 3×3 矩阵、`accelerometer.status: ok`、`static.has_static: true` 和 `static.seconds >= 5`。`result/imu_evaluation.json` 必须有 `qualified: true`；不合格的评价文件不能作为 Step3 输入。

IMU 参数还包括 `rate_hz`、`gravity_reference_m_s2` 和 `allan.gyro/accel` 的噪声密度与随机游走。校正规则是 `omega_true = raw - gyroscope.bias_rad_s`、`a_true = accelerometer.correction_matrix @ (raw - accelerometer.bias_m_s2)`；静态数据本身不提供 IMU 相对相机的位姿，该位姿在 Step3 求解。

## Step3

依次选择 Step1 的 `camera.yaml`、Step2 的 `imu.yaml`、动态 AprilGrid/IMU 录制文件夹。上传前校验 YAML、设备序列号、原始分辨率、帧数、时间戳及相机/IMU 时间重叠。服务端要求左右 CSV 行数相等；仅在尾部相差极少帧时以无重编码方式裁齐视频和 CSV，并保留被采用帧的原始时间戳。

`result/local` 保存所选参数、评价文件、服务端输入及上传包。窗口分别显示实际发送字节的上传进度和服务端反馈的计算进度。完成后云端原始文件保存在 `result/cloud`，最终 `result/calibration.yaml` 包含本地锁定的双目内外参、IMU 参数、云端 `T_cam_imu` / `T_imu_cam` 及各相机 timeshift。服务地址读取 `../dist/config.json` 的 `kalibr_service`。

### Step3 输入与上传格式

Step3 的原始动态录制文件夹必须同时具备 Step1 的两路视频和两份相机 CSV，以及 Step2 所述的 `imu_NNN.csv`。相机和 IMU 使用同一绝对纳秒时间基准，三路数据至少重叠 5 秒；视频宽高必须与 Step1 YAML 的 `camera.cam0/cam1.resolution` 完全一致。若三个文件夹的 `manifest.json` 提供了 `device.serial`，它们应为同一设备。

文件选择框中选择 `result/camera.yaml` 和 `result/imu.yaml`，其旁边必须分别有 `camera_evaluation.json`、`imu_evaluation.json`。当前服务器转换仅支持 `pinhole + equidistant`（KB4）：每目 `intrinsics` 按 `[fx, fy, cx, cy]` 排列，`distortion_coeffs` 为四个 KB4 系数，`resolution` 为 `[宽, 高]`；`camera.cam1.T_cn_cnm1` 与 `stereo.T_cam1_cam0` 是 cam0 到 cam1 的 4×4 刚体变换，平移单位为米。Step3 会拒绝不支持的相机模型、非法矩阵和不合格报告：每目留出角点至少 64 个且 RMS 不超过 3 px；双目训练至少 12 对、留出至少 3 对，双向交叉投影各至少 64 个角点且 RMS 不超过 5 px。

服务端输入由脚本自动生成，不需手工改名。上传包中的主要文件如下：

```text
<job_key>/
  rgb_left_camera.mp4       rgb_left_camera.csv
  rgb_right_camera.mp4      rgb_right_camera.csv
  gyro_head.csv             acc_head.csv
  camchain.yaml             camera_param.yaml
  imu0_intrinsics.yaml      local_report.json
  bundle.json
  local/camera.yaml         local/camera_evaluation.json
  local/imu.yaml            local/imu_evaluation.json
```

左右视频保持原始像素尺寸；转换后的相机 CSV 为 `frame_index,timestamp_ns`，IMU CSV 为 `timestamp_ns,gyro_x,gyro_y,gyro_z` 或 `timestamp_ns,acc_x,acc_y,acc_z`。服务器要求两路相机 CSV 行数相等；若尾部仅相差不超过 `max(3, 较短路帧数的 0.1%)`，脚本以无重编码方式裁去多余尾帧并同步裁去对应 CSV 尾行，超过该范围就拒绝上传，不补造时间戳。最终 YAML 位于动态录制文件夹的 `result/calibration.yaml`，云端原件按任务键保存在 `result/cloud/<job_key>/`。

请确认任何少量帧数差确实发生在录制尾部；若中途丢帧而 CSV 行顺序已错位，应重新导出原始数据。最终 `calibration.yaml` 保留 Step1 的 `board`、`camera.cam0/cam1` 内参与 `stereo.T_cam1_cam0`，保留 Step2 的 `imu` 参数；在每个相机块新增云端 `T_cam_imu`、其逆 `T_imu_cam`、`timeshift_cam_imu_s`。时间偏移约定是 `t_imu = t_camera + timeshift_cam_imu`，`stereo.locked: true` 表示双目几何沿用本地结果。

命令行调用示例：

```powershell
..\envs\standalone_calibration\Scripts\python.exe step1_camera.py --session C:\path\to\session --lens severe --tag-size 0.088 --tag-spacing 0.3
..\envs\standalone_calibration\Scripts\python.exe step2_imu.py --session C:\path\to\static_session
..\envs\standalone_calibration\Scripts\python.exe step3_imu_camera.py --camera C:\path\to\camera.yaml --imu C:\path\to\imu.yaml --session C:\path\to\motion_session
```

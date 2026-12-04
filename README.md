# 三部分标定软件使用说明

本软件按以下顺序完成标定：

1. `camera.bat`：双目相机内参和双目外参。
2. `imu.bat`：IMU 偏置、加速度计校正和噪声参数。
3. `relative_pose.bat`：上传动态数据到标定服务器，求解相机与 IMU 的相对位姿和时间偏移。

普通使用者只需要运行项目根目录的三个 BAT 文件，不需要进入 `_internal`。

## 目录结构

```text
标定/
  camera.bat
  imu.bat
  relative_pose.bat
  README.md
  camera/                      Camera 标定代码
  imu/                         IMU 标定代码
  relative_pose/               Step3 相机-IMU 标定代码
  data/
    Datasets/                  原始录制
    Datasets_decode/           解码后的标定数据
  result/
    <设备或数据唯一标识>/
      camera/                  Camera 计算结果
      imu/                     IMU 计算结果
      relative_pose/           Step3 本地、上传和云端结果
  report/
    <设备或数据唯一标识>/
      validation.yaml          最终精简标定参数
      check/                   重投影误差图片
  _internal/                   公共模块、运行环境、测试、工具和历史资料
```

`result` 是完整计算结果和排查资料，`report` 是交付给参数使用者的精简结果。两者用途不同。

## 使用前准备

- 推荐使用 Windows 64 位系统。
- 软件使用 `_internal/runtime/envs/standalone_calibration` 中的 Python 环境。
- GitHub 版本附带 `_internal/runtime/standalone_calibration_env.zip`。首次运行 BAT 时，如果环境目录不存在，会自动解压到项目内的相对路径。
- Windows 虚拟环境仍可能因目标电脑的 Python 安装位置不同而不可直接复用。启动器会先验证环境；验证失败时调用 `setup_environment.bat`，使用本机 Python 3.12 和 `requirements-runtime.txt` 自动重建。
- 如果换到新电脑且环境不存在，先安装 64 位 Python 3.12，然后执行：

```powershell
.\_internal\runtime\setup_environment.bat
```

- Step3 需要连接标定服务器。配置文件是 `_internal/runtime/dist/config.json`，当前标定服务为 `8.149.140.93:80`。
- 三个步骤必须使用同一个“设备或数据唯一标识”，否则 Step3 无法自动关联 Camera 和 IMU 结果。

## 唯一标识和输出目录

每个 BAT 都会要求填写设备或数据唯一标识。程序优先从输入数据的 `manifest.json` 中读取设备序列号并作为默认值，例如：

```text
0000126102000088
```

使用者可以修改默认值。标识只能包含字母、数字、点、下划线和短横线；其他字符会转换为下划线。

随后选择结果根目录，默认选择项目的 `result`。程序最终输出路径为：

```text
<结果根目录>/<唯一标识>/<步骤名称>
```

例如 Camera 输出为：

```text
result/0000126102000088/camera/
```

不同设备使用不同唯一标识，可以避免结果互相覆盖。

## Step1：Camera 标定

双击：

```text
camera.bat
```

操作顺序：

1. 选择一组双目 Camera 标定数据文件夹。
2. 程序询问是否继续添加其他 Camera 标定数据组。联合标定多组数据时选择“是”，完成选择后选“否”。
3. 填写或确认设备/数据唯一标识。
4. 选择结果根目录，通常选择项目中的 `result`。
5. 选择普通畸变或强畸变模式。
6. 程序检查数据中是否包含完整标定板参数。
7. 如果标定板参数完整，直接使用记录值，不再重复询问。
8. 如果缺失，则填写 Tag 行数、列数、Tag 外边长、间距比例、边框位数和 Tag 家族。
9. 程序执行角点检测、单目内参拟合、双目外参拟合和留出数据评价。

Camera 输入文件夹至少需要：

```text
cam0_000.mp4
cam1_000.mp4
cam0.csv
cam1.csv
manifest.json                 可选，但建议保留设备和标定板信息
```

分段视频可以继续使用 `cam0_001.mp4`、`cam1_001.mp4` 等名称。

输出位置：

```text
result/<唯一标识>/camera/
```

主要文件：

- `camera.yaml`：双目内参、畸变参数和双目外参。
- `camera_evaluation.json`：留出集误差、空间 8×8 分区统计和质量评价。
- `detection_cache/`：角点检测缓存，用于复算和排查。

如果数据不足、左右相机分辨率不一致、时间戳不合格或标定板参数冲突，程序会停止并提示错误。

## Step2：IMU 标定

双击：

```text
imu.bat
```

操作顺序：

1. 选择静态多姿态 IMU 标定数据文件夹。
2. 填写或确认设备/数据唯一标识，必须与 Camera 使用的标识一致。
3. 选择结果根目录，通常选择项目中的 `result`。
4. 程序检查 IMU 时间戳、数值合法性、静止区间和六面姿态覆盖。
5. 程序计算陀螺仪偏置、加速度计偏置、加速度计校正矩阵和 Allan 噪声参数。

IMU 输入文件夹需要：

```text
imu_000.csv
manifest.json                 建议保留设备序列号
```

多段数据可以继续使用 `imu_001.csv` 等名称。

输出位置：

```text
result/<唯一标识>/imu/
```

主要文件：

- `imu.yaml`：可供 Step3 和下游程序使用的 IMU 参数。
- `imu_evaluation.json`：静止区间、六面覆盖和拟合质量。
- `work/`：内部计算文件。

不满足静止时长、六面覆盖或拟合门限时，程序不会发布有效 IMU 参数。

## Step3：相机和 IMU 相对位姿

开始 Step3 前，必须先完成同一唯一标识下的 Camera 和 IMU 标定。

双击：

```text
relative_pose.bat
```

操作顺序：

1. 选择 Step1 生成的 `camera.yaml`。
2. 选择 Step2 生成的 `imu.yaml`。
3. 选择包含双目视频和 IMU 的动态 Step3 数据文件夹。
4. 程序校验 Camera、IMU 和动态数据的设备序列号、分辨率、时间戳及数据重叠。
5. 填写或确认设备/数据唯一标识，必须与前两步一致。
6. 选择结果根目录，通常选择项目中的 `result`。
7. 程序探测服务器状态。
8. 服务器可用时，程序准备上传包并显示上传进度。
9. 上传完成后，程序轮询服务器并显示求解进度。
10. 服务器成功后，程序自动下载全部结果并验证下载文件。
11. 程序校验云端结果是否与锁定的双目参数一致，并执行内部质量门限。
12. 质量通过后写入 `result`，并自动生成精简 `report`。

Step3 输入文件夹需要：

```text
cam0_000.mp4
cam1_000.mp4
cam0.csv
cam1.csv
imu_000.csv
manifest.json
```

输出位置：

```text
result/<唯一标识>/relative_pose/
```

主要内容：

- `calibration.yaml`：内部完整集成结果。
- `step3_quality_report.json`：内部质量检查和服务器任务信息。
- `local/`：本次实际上传使用的 Camera、IMU 参数和上传包。
- `cloud/`：服务器返回的 YAML、文本报告、PDF、日志和验证文件。

服务器不可达、上传失败、服务器求解失败、轮询超时、下载校验失败或质量门限不通过时，GUI 会弹窗显示具体错误。失败结果不会发布到 `report`。

## 最终 Report

Step3 成功且通过内部质量检查后，自动生成：

```text
report/<唯一标识>/
  validation.yaml
  check/
    cam0_self/
      mean_px.png
      rms_px.png
      p95_px.png
    cam1_self/
      mean_px.png
      rms_px.png
      p95_px.png
    cam0_to_cam1/
      mean_px.png
      rms_px.png
      p95_px.png
    cam1_to_cam0/
      mean_px.png
      rms_px.png
      p95_px.png
```

### validation.yaml

这是供下游程序和参数使用者读取的精简参数文件，只包含：

- 设备序列号。
- 坐标变换和时间偏移约定。
- cam0、cam1 的相机模型、畸变模型、内参、畸变参数和分辨率。
- cam0、cam1 的 `T_cam_imu`。
- cam0、cam1 的 `timeshift_cam_imu_s`。
- 双目 `T_cam1_cam0` 和基线。
- IMU 数据频率和重力参考值。
- 陀螺仪偏置、噪声密度和随机游走。
- 加速度计偏置、校正矩阵、噪声密度和随机游走。

它不会包含：

- 本地文件路径。
- 服务器 Job ID 或 Job Key。
- 质量实测值和门限。
- 采集协议诊断和历史复核信息。
- 重复的逆变换矩阵。

完整计算和审计信息仍保留在 `result/<唯一标识>/relative_pose/`。

### check 重投影误差图片

四个目录含义：

- `cam0_self`：cam0 自身内参重投影误差。
- `cam1_self`：cam1 自身内参重投影误差。
- `cam0_to_cam1`：由 cam0 位姿和双目外参投影到 cam1 的误差。
- `cam1_to_cam0`：由 cam1 位姿和双目外参投影到 cam0 的误差。

每类生成三张图片：

- `mean_px.png`：平均误差。
- `rms_px.png`：均方根误差，对较大误差更敏感。
- `p95_px.png`：95% 观测误差不超过的值。

图片将原图划分为 8×8 网格。每个格子直接显示误差值和观测数量 `n`，单位为原图像素 `px`。右侧色条显示颜色对应的误差范围；灰色 `N/A` 表示该区域没有观测，不代表误差为零。

## 命令行使用

三个入口都支持 `--help`。示例：

```powershell
.\camera.bat --session .\data\Datasets_decode\h265_0000126102000088_20261201_164144 --session .\data\Datasets_decode\h265_0000126102000088_20261201_164731 --identifier 0000126102000088 --lens severe --tag-rows 6 --tag-cols 6 --tag-size 0.088 --tag-spacing 0.3 --flip-x

.\imu.bat --session .\data\Datasets_decode\h265_0000126102000088_20261201_162303 --identifier 0000126102000088 --skip-first-s 180

.\relative_pose.bat --session .\data\Datasets_decode\h265_0000126102000088_20261201_165326 --identifier 0000126102000088
```

也可以通过 `--output` 直接指定某一步最终输出目录。指定 `--output` 时，应确保路径仍能清楚区分设备和步骤。

## 自检

运行：

```powershell
& .\_internal\runtime\envs\standalone_calibration\Scripts\python.exe .\_internal\check.py
```

自检包括：

- 三个入口能否启动。
- 唯一标识和输出目录规则。
- Camera 关键算法测试。
- IMU 六面姿态测试。
- Step3 采样策略测试。
- 报告精简字段测试。
- 四类误差目录及 12 张图片生成测试。

自检通过只能证明代码、入口和报告生成逻辑正常。新的设备仍应完成实际 Camera、IMU 和 Step3 数据标定。

## 已验证状态

2026-12-04 已使用数据组 `h265_0000126102000088_20261201_165326` 在新服务器 `8.149.140.93:80` 完成一次真实 Step3：上传、服务器 Kalibr 求解、轮询、下载和本地质量检查均成功。结果保存在：

```text
result/0000126102000088/relative_pose/
report/0000126102000088/
```

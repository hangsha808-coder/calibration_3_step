# standalone_steps 依赖清单

本压缩包以 `standalone_steps` 中的三个正式入口为核心：

- `step1_camera.bat` / `step1_camera.py`
- `step2_imu.bat` / `step2_imu.py`
- `step3_imu_camera.bat` / `step3_imu_camera.py`

## 已随包附带的本地文件

- `standalone_steps/`：原目录全部有效文件（排除了 `__pycache__`、`.pyc` 和 Office 临时锁文件）。
- `dist/board_config.py`：标定板参数解析与校验。
- `dist/capture_protocol.py`：采集格式定义。
- `dist/bundle_core.py`、`dist/calib_jobs.py`、`dist/calib_local.py`：Step3 上传、轮询和结果处理。
- `dist/config.json`、`dist/config.example.json`：Step3 服务配置。
- `dist/tools/calib/`、`dist/tools/check/`、`dist/tools/kalibr/`、`dist/tools/compatibility/` 和 `dist/tools/_paths.py`：Step2 求解、格式兼容及相关算法模块。
- `wheelhouse/`：Windows x64 / CPython 3.12 的离线 Python 安装包。

## Python 依赖

正式三步流程依赖 NumPy、OpenCV contrib、SciPy、PyYAML 和 imageio-ffmpeg。目录中的 Word/Excel 文档生成脚本还依赖 python-docx、openpyxl 和 lxml。具体锁定版本见 `requirements-runtime.txt`。

首次使用时，先安装 64 位 Python 3.12（标准安装，需含 tkinter 和 Python Launcher），解压后双击 `setup_environment.bat`。它会在当前目录创建 `envs/standalone_calibration`，并完全从 `wheelhouse` 离线安装依赖。随后可直接双击 `standalone_steps` 中的三个正式 BAT 文件。

## 无法打包为普通文件的外部条件

- Step1、Step2、Step3 都需要用户在运行时选择对应的 SOL 采集数据；采集数据不是程序依赖，未打包。
- Step3 需要连接 `dist/config.json` 中的 `kalibr_service`。远程服务本身无法放入 ZIP。
- Python 3.12 解释器未放入 ZIP；虚拟环境不能可靠地跨机器直接复制，因此改为附带离线 wheel 和一键建环境脚本。

## 未包含的大体积历史数据

原项目 `dist/input`、`dist/calib_bundles`、`dist/Calibration_results`、`dist/output`、`dist/runtime` 中的是历史输入、实验结果、运行状态或日志，不是三个正式入口的代码依赖，因此未打包。部分研究/导出脚本若使用其默认参数，仍可能要求用户另行提供这些实验数据。

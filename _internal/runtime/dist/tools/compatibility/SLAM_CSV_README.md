# SLAM 上传格式兼容

入口：`slam_csv.write_upload_file(archive, source, arcname)`，已由 `bundle_jobs._zip` 调用。

- 新相机格式 `timestamp_ns`：输出 `frame_index,timestamp_ns`，帧号为从 0 开始的有效数据行序号，不冒充设备原始计数器，不填补缺帧。
- 旧相机格式含 `frame_index`：保留帧号和纳秒时间戳，按列名读取。
- 新 IMU 格式 `timestamp_ns,gyro_x,gyro_y,gyro_z` 或加速度列：复用 `imu_csv` 转为 `#timestamp[ns]` 的旧上传格式。
- 旧 IMU 格式：同样经过标定共用读取器规范输出。
- IMU 沿用采集协议：角速度 rad/s、加速度 m/s²，不根据数值猜测单位，不进行未经声明的单位转换。
- 不修改原始文件，不改时间基准，不插值；相机时间戳或帧号非递增、时间戳非整数、IMU 非有限值等直接报错。
- 标定上传继续使用原 `imu_csv` 入口，SLAM 专用相机适配不改变标定行为。

运行中的服务已导入旧 Python 模块，需要正常退出后重新启动才会加载此修改；不要在仍有采集或计算任务时强行退出。之前生成的交付包未自动更新。

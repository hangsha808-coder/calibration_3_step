# Step1 多组视频双目标定

正式 Step1 入口为 `step1_camera.py`，输出仍为 `camera.yaml` 和
`camera_evaluation.json`，可直接交给现有 Step3。生产模型固定为
`pinhole + equidistant (KB4)`，每目只有四个 KB4 畸变系数。

## 已确定的生产方案

- 可输入一组或多组双目视频；所有组共同训练同一套双目参数。
- 第一轮每 12 帧取 1 帧；若平衡后的 cam0、cam1 或双目训练容量任一项不足 120，则保留首轮结果并补采每 7 帧序列中的新增帧。左右目按时间戳最近邻匹配，允许差值不超过 2 ms。
- 单目每个相机最多使用 120 个训练视图，双目最多使用 120 个训练帧对；各视频组等量或最多相差 1 个样本，较长视频等距抽取。
- 先只使用原生 AprilTag 拟合参考 KB4 内参，再运行逆投影补检。
- 强畸变逆投影将整块标定板平面一次映射到带留白的 `900 x 900` 正方形画布，使画面中可见的板上 Tag 在同一正视图中检测；不再使用五方向切平面作为生产方案。
- 原生角点优先，逆投影只补充原生检测缺失的 Tag。
- 单目和双目各执行一次基础拟合，按整视图/整帧对删除离群数据，再重拟合一次。
- 不添加切向畸变 `p1/p2`，不执行显式 IPPE 分支枚举。
- 检测结果保存在输出目录的 `detection_cache` 中；输入文件、大小、修改时间和 SHA-256 变化时自动失效。

## 数据采集优先级：9 点、3 轴、3 距

`stride=12` 为第一轮时间抽帧规则，数据不足时补采 `stride=7`；`9 点 × 3 轴 × 3 距` 是录制时的
空间覆盖规则，两者必须同时满足。完整覆盖矩阵包含 81 个单元，每个单元至少
保留 3 个经过首轮或补采后仍然同步、清晰且 Tag 数量合格的帧，建议保留 5 个。

### 9 点

以 cam0 中左右目共享 Tag 角点的整体中心作为位置参考，使标定板依次覆盖：

```text
左上  上中  右上
中左  中心  中右
左下  下中  右下
```

cam1 同时必须保留足够共享 Tag。板可以靠近画面边缘，但用于姿态的 Tag 四角
不能被图像边界截断。

### 3 轴

- X 轴俯仰：正负方向都要有，总跨度至少 40°，建议约 -30°/0°/+30°。
- Y 轴偏航：正负方向都要有，总跨度至少 40°，建议约 -30°/0°/+30°。
- Z 轴滚转：正负方向都要有，总跨度至少 60°，建议约 -45°/0°/+45°。

每个组合使用一个主旋转轴，允许附带小幅其他轴变化，但不能只做平移，也不能
让三个轴始终同步耦合。

### 3 距及最远距离预测

先以已有或工厂内参计算 `f_min=min(fx,fy)`。正视、中心、静止状态下，以稳定
识别所需的 Tag 短边 `20 px` 做初步估计：

```text
d0 ≈ f_min × tag_size / 20 px
```

在约 `0.70/0.85/1.00/1.15 × d0` 距离各测试至少 30 帧，并在通过/失败区间
继续二分。最远可识别距离 `d_max` 定义为：两个相机至少 90% 测试帧均有
不少于 8 个共享 Tag，Tag 短边 P10 不低于 16 px、短边中位数不低于 20 px，
且角点质量和几何门控合格的最远距离。`12 px` 只是辅助检测绝对短边下限，
不能作为稳定采集目标。

再测量板在两目都完整可见且保留约 10% 边界余量的最近距离 `d_fit`，三档设置为：

```text
d_near = max(1.15 × d_fit, 0.30 × d_max)
d_far  = 0.85 × d_max
d_mid  = sqrt(d_near × d_far)
```

若 `d_near >= d_far`，说明有效距离范围不足，应增大 Tag、改善曝光/清晰度或调整
镜头后重新预检。建议按 near、mid、far 分层采集，每层完成九点和三轴，再根据
81 单元覆盖表补采空缺。

## 逆投影候选的 5 px 门限

一帧至少原生检测到 4 个 Tag 时，Step1 用这些原生 Tag 和参考 KB4 内参
稳健求解板位姿，并删除位姿残差超过 5 px 的原生 Tag。然后根据板位姿将整块板平面
重采样为一幅带留白的 `900 x 900` 正方形图像，在该正视图中检测 Tag。对每个仅由
逆投影找到的候选 Tag，将检测角点投回原图并在原始灰度图上做亚像素和梯度精修，
再将其已知三维角点投影回原图，
候选四角与预测四角的二维 RMS 不超过 5 px 才接纳。少于 4 个原生 Tag、
原生板位姿求解失败或 RMS 超限时，该候选会被拒绝并写入缓存审计记录。

这个门限不是“最终模型误差删点”。评价阶段另有一个固定参考门控：若一个
Tag 的任意参考角点误差超过 5 px，则评价时删除整个 Tag。评价集合由参考
内参和参考姿态确定，最终模型不能根据自己的误差改变评价集合。

## 异常清理与评价

单目初拟合后计算每个视图 RMS，双目初拟合后计算每个同步帧对 RMS。两者均
使用以下门限删除完整观测，然后只重拟合一次：

```text
max(2 px, median + 4 * 1.4826 * MAD)
```

留出评价仍按各视频自身的 20 秒时间块划分。参考姿态先用训练数据得到的
原生参考内参求解，再对最终内参从该姿态开始做局部优化。评价报告包含：

- cam0 自投影；
- cam1 自投影；
- cam0 姿态投影到 cam1；
- cam1 姿态投影到 cam0；
- 每项 mean、RMS、median、P95、max；
- 以最终光轴为圆心、每 10 px 一档的半径 mean/P95 数据。

参考评价还会清理不一致的整帧对：自投影门限下限 5 px，相对旋转门限下限
2 度，相对平移门限下限 0.02 m；清理规则、数量和最终接纳数量全部写入
`camera_evaluation.json`。

## 命令行

单组视频默认输出到该组的 `result`：

```powershell
..\envs\standalone_calibration\Scripts\python.exe step1_camera.py `
  --session C:\data\take1 --lens severe --tag-size 0.088
```

多组视频重复填写 `--session`，并指定公共输出目录：

```powershell
..\envs\standalone_calibration\Scripts\python.exe step1_camera.py `
  --session C:\data\take1 `
  --session C:\data\take2 `
  --session C:\data\take3 `
  --output C:\data\step1_joint_result `
  --lens severe --tag-size 0.088 --tag-spacing 0.3
```

也可使用配置文件：

```powershell
..\envs\standalone_calibration\Scripts\python.exe step1_camera.py `
  --config step1_camera_config.example.json
```

配置文件中的相对路径以配置文件所在目录为基准。双击 `step1_camera.bat` 时，
GUI 可连续添加多个录制文件夹；多组输入还会要求选择公共结果目录。

## 输出与兼容性

```text
result/
  camera.yaml
  camera_evaluation.json
  detection_cache/
    01_<session>_native.json.gz
    01_<session>_native_stride12_plus_7.json.gz  # 仅在触发补采时生成
    01_<session>_severe.json.gz
    01_<session>_severe_stride12_plus_7.json.gz  # 强畸变且触发补采时生成
```

`camera.yaml` 继续使用 `schema_version: 1`，保留 `camera.cam0`、
`camera.cam1`、`camera.cam1.T_cn_cnm1`、`stereo.T_cam1_cam0` 和
`stereo.T_cam0_cam1`。`camera_evaluation.json` 保留 Step3 校验所需的
`mono.*.heldout_px`、训练/留出帧对数量和双向交叉投影字段，并额外记录输入
绝对路径、文件哈希、平衡抽样、逆投影候选及全部异常删除统计。

## 当前计算优化与历史结果

2026-11-24 的 SOL/E 独立 D 集实验中，`stride6_v120_p120` 与
`stride12_v90_p90` 均通过四项 RMS/P95 非劣门限。当前 Standalone Step1 采用
两级策略：先以 stride12 控制常规检测成本，平衡后的合格数据不足 120 时再补采
stride7 的新增帧，并将最终单目/双目训练上限保持为 120。该 `12 ∪ 7` 触发策略
是后续生产规则，不等同于实验中的固定 stride6 配置；首次触发补采时的实际耗时
和质量仍会完整写入本次 `camera_evaluation.json`。检测缓存签名记录两级 stride，
不同采样策略的缓存不会混用。

此前生产版使用固定步长 6 且没有全局训练上限；目录中的历史 DOCX/PDF、报告
生成脚本和导出脚本仍描述当时的实验结论，不代表当前运行策略。KB4 模型、
5 px 逆投影候选门控、整视图/整帧对稳健清理、留出评价和 `camera.yaml` 架构
均未改变；显式 IPPE 和生产切向参数仍未进入正式 Step1。

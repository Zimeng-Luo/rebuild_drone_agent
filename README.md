# 航境 · AEROSCAPE

面向无人机影像的三维重建工作台。输入一个航拍视频或连续照片目录，完成关键帧筛选、重叠分块、VGGT 重建、Sim3 对齐与点云导出，并在浏览器中查看任务状态、日志和三维结果。

本项目为大一年度项目《无人机大场景三维重建系统研究》的结题工程实现。重建核心沿用 VGGT-1B，服务端为 FastAPI，前端为 Three.js。

## 已有能力

- 视频输入与图像目录输入。视频默认按每秒 3 帧抽取（本次约 30 fps 素材对应每 10 帧取 1 帧），图像可设置采样间隔。
- 三遍关键帧筛选（质量分、近邻去重、全局覆盖），30 帧分块与 15 帧重叠，可选 SegFormer 天空掩码。
- VGGT 深度与相机预测；相邻块用鲁棒重加权的 Umeyama 求相似变换初值，非相邻块做回环候选，再用 soft_l1 损失的图优化做全局平差以抑制累积漂移。
- GLB 与 PLY 点云导出、置信度百分位过滤、可选体素降采样。
- 中文工作台：本地上传、服务器示例、路径输入、有界任务队列、可配置并发、阶段与日志、取消、失败重试、历史记录、结果下载。
- Three.js 查看器：按需加载 GLB 与 PLY、旋转平移缩放、重置视角、深浅色背景切换、点大小调节与全屏。

## 快速启动

目标环境是 Linux，Python 3.10+。任务管理使用 Linux 进程组、`flock` 和父进程退出信号。GPU 重建需要有一定显存的 NVIDIA 显卡，GPU 名称与剩余磁盘可在页面查看。首次推理会下载 VGGT 权重，启用天空过滤时还需下载 SegFormer。

在现有服务器上：

```bash
cd /home/zimeng/rebuild_drone_agent
conda activate rebuild_drone_agent
python -m pip install -r requirements-dev.txt
cd frontend
npm ci
npm run check
npm run build
cd ..
nvidia-smi
# 根据实时占用选择空闲卡，下面以物理 0 号卡为例
CUDA_VISIBLE_DEVICES=0 python -m app.server --host 127.0.0.1 --port 7860
```

浏览器打开 <http://127.0.0.1:7860>。若服务位于远端，在本机另开终端建立 SSH 转发：

```bash
ssh -p 21102 -L 7860:127.0.0.1:7860 zimeng@9aaf14c8c684a539.natapp.cc
```

新环境请先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 安装匹配 CUDA 的 `torch` / `torchvision`，再安装项目依赖。前端构建建议 Node.js 22.12+ 或 24 LTS（Vite 7 要求 Node 20.19+ / 22.12+）。构建产物自动写入后端静态目录，只改前端源码后也要重新构建。

默认 Hugging Face 端点为 `https://hf-mirror.com`，可在启动前用 `HF_ENDPOINT` 覆盖，已有缓存权重会复用。

## 使用方式

1. 选择本地上传、服务器示例，或输入服务器上的视频文件、图像目录路径。
2. 输入可选任务名称，设置图像采样间隔。视频采样率由配置中的 `VIDEO_EXTRACT_FPS` 控制，图像采样间隔不会改变视频采样率。
3. 按需开启天空过滤、点云降采样，或调整置信度过滤百分位。百分位为 0 表示不额外过滤，数值增加会减少保留点。
4. 启动后查看真实流水线阶段、设备与日志。默认 1 个执行槽位、最多 8 个等待任务，等待任务按提交顺序推进，可取消等待或运行任务。
5. 完成后点击产物旁的“查看”加载模型，或直接下载。切换历史任务不会自动下载模型；失败、取消或中断的任务可点击“重试”，保留原记录并创建新任务。

任务详情面板提供一张结构化摘要卡，展开后可见总耗时、关键帧数与保留率、分块构成、产物体积、三大阶段耗时占比、最耗时步骤、产物格式分布、峰值资源与拼接模式。摘要随任务快照刷新，展开状态会保留。

上传要求：单次一个视频，或至少两张图片，不能混合视频与图片。最多 10000 个文件，总体积不超过 8 GiB，单张图片不超过 100 MiB。上传只检查格式与大小，文件损坏等问题由实际解码阶段报告。

服务器示例从 `data/example` 中扫描。路径输入指向运行服务的机器，可使用其上已有素材。此版用于本机或 SSH 转发后的受信访问，一个后端进程管理本项目队列，无登录系统。多卡并发不协调其他用户或其他项目对 GPU 的使用，运行前仍需检查占用。

三维导出是点云，不是带纹理的三角网格，GLB 采用 glTF 的 POINTS 图元。当前版本按图像内容重建，输出为相对尺度，数据结构预留了 GPS 字段供后续接入地理定位。

## 队列与多卡并发

默认 `--max-concurrent 1 --max-queue 8`。执行槽位已满时新任务进入等待队列，等待队列也满时明确拒绝。`--max-queue 0` 表示只接受能立即执行的任务。取消运行任务时先终止并回收该任务进程组，再让下一个任务使用槽位；取消排队任务不影响运行中的任务。

要同时执行两个任务，先确认两张卡都空闲，再显式配置独立 GPU 池，例如：

```bash
nvidia-smi
# 仅当物理 0、1 号卡当时均空闲时使用
python -m app.server --host 127.0.0.1 --port 7860 --gpu-devices 0,1 --max-concurrent 2 --max-queue 8
```

每个执行槽位只绑定一张卡，worker 通过 `CUDA_VISIBLE_DEVICES` 只看到分配给自己的 GPU。也可使用完整 GPU UUID，但一个池中不能混用编号与 UUID，不能重复设备；并发数不能超过池的设备数。没有 `--gpu-devices` 时只接受单卡 `CUDA_VISIBLE_DEVICES` 配置。未明确指定可用设备时，页面可正常浏览历史和下载，提交任务会提示先配置 GPU。

失败、取消或中断后点击“重试”，会重新检查输入是否存在、参数是否合法，并生成新任务 ID，原任务及其日志保留。等待与运行任务在服务关闭时均标记为 interrupted，重启后不会自动恢复，避免在未检查 GPU 占用的情况下开始推理。队列与历史属于一个后端进程，不要使用多个 Uvicorn worker。

## 命令行

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 python main.py data/example/01.mp4 --read-type video
CUDA_VISIBLE_DEVICES=0 python main.py /absolute/path/to/images --read-type image --image-sample-interval 3
CUDA_VISIBLE_DEVICES=0 python main.py /absolute/path/to/images --read-type image --remove-mask --pointcloud-downsample
python main.py --help
```

默认值集中在 `config/__init__.py`。`--remove-mask` / `--no-remove-mask` 和 `--pointcloud-downsample` / `--no-pointcloud-downsample` 可显式覆盖配置，GLB 与 PLY 分别支持置信度百分位参数。Python 调用入口为 `main.run_pipeline(...)`。

## 目录与产物

```text
app/                     FastAPI API、任务管理、隔离的流水线 worker
frontend/                Vite + 原生 JavaScript + Three.js 前端源码与锁文件
app/static/              前端构建结果（不纳入 Git）
main.py                  命令行与完整流水线入口
config/                  默认配置
pipeline/                预处理、重建、对齐阶段编排
src/                     图像与关键帧、几何、导出等实现
utils/vggt/              已纳入版本管理的 VGGT 参考实现
scripts/                 数据与导出辅助工具、基线复现、图表生成、结果清理
docs/                    结题报告 PDF、答辩讲稿与演示脚本
tests/                   流水线回归与工作台 API 测试
data/example/            本地输入素材（不纳入 Git）
data/uploads/            工作台上传素材（不纳入 Git）
data/workbench/jobs/     请求、任务状态、worker 日志（不纳入 Git）
data/result/             重建结果（不纳入 Git）
```

工作台结果位于 `data/result/workbench/<job_id>/<task_id>/`，常见产物有 `aligned.glb`、`aligned.ply`、启用降采样时的附加文件，以及 JSON 格式的 `task_summary.log`。命令行任务默认写入 `data/result/<task_id>/`。成功任务会清除分块中间文件，失败或取消任务可能保留中间文件供排查。

### 运行证据

筛选后至少需要两个不同帧 ID，不足时在重新加载筛选图像、天空过滤与 VGGT 推理前停止，并写入原因。重建入口另按所有分块的唯一帧 ID 检查，重叠块中重复的一帧不能凑成两帧。该门槛只排除单帧输入，不保证视角差异、重建完整度或精度。

- `preprocess_evidence.json`：实际采样后扫描数、保留帧 ID、保留比例、各块规模、推理帧次与去重后的唯一帧数。扫描数不是原视频总帧数；重建或对齐异常时在已有文件中补充失败阶段与原因。
- `alignment_evidence.json`：区分回环请求开启、候选与有效约束、优化尝试、采用与回退原因。单块及不足三个分块的运行不会被记为已完成回环优化。
- 成功摘要的 `parameters.run_evidence` 引用上述证据，并标明单块或跨块处理范围。这些文件在成功清理中间结果后保留，记录执行事实，不是几何质量评估。

回环候选排除相邻块与相同帧 ID 的配对；优化失败、抛出异常或产生非有限参数与变换时回退顺序对齐。只有优化结果确实采用才记录 `loop_optimized`。

## 实测结果

主样例为学校主楼的 4K 航拍视频，3840×2160、30 fps、128.8 秒、3861 帧，覆盖东西 329 米、南北 340 米，航高 92 米。在单张 RTX 4090 上端到端耗时 466.0 秒，产出 5 个分块共 81 帧的稠密点云。

| 阶段 | 耗时 / s | 占比 / % |
|---|---|---|
| 影像预处理 | 141.8 | 30.4 |
| 分块重建 | 26.2 | 5.6 |
| 对齐与拼接 | 297.6 | 63.9 |
| 合计 | 466.0 | 99.9 |

分块重建的 26.2 秒里模型加载 10.6 秒，五个分块的纯推理合计 15.5 秒，只占全流程 3.3%。对齐与拼接的 297.6 秒里几何优化 69.5 秒，导出 GLB 与 PLY 合计 228.1 秒，单独占全流程 48.9%。瓶颈因此落在数据读写与序列化，不在 GPU 推理。

关键帧链路：3861 帧按每秒 3 帧采样得 387 个候选，筛选保留 81 个唯一帧，保留率 20.9%，唯一帧只占视频总帧的 2.1%；按滑动窗口切成 30、30、30、30、21 帧共 5 块，相邻块之间重叠 15 帧占块长 50%，实际送入网络 141 个推理帧次，其中 60 个是重叠重复帧。

筛选分三遍，评分项都是确定性计算。第一遍按拉普拉斯方差衡量的清晰度 0.35、曝光分 0.25、ORB 特征点数 0.25、与前一关键帧的图像差异 0.15 加权，取质量分靠前的三倍目标数作候选；第二遍做近邻去重，帧号间隔小于 2 且 ORB 描述子匹配率高于 0.88 的视为重复，只留质量分更高的那一帧；第三遍按时间间距 0.4、位姿差异 0.3、描述子新颖度 0.3 算覆盖度，再与质量分按 0.55 比 0.45 合成总分，逐次挑出覆盖最分散的帧。

资源峰值：显存分配 8.4 GB，缓存预留 14.8 GB（约占单张 24 GB 卡六成），内存 9.7 GB，CPU 14230%（该工作站共 152 个逻辑核）。产物体积 1086.8 MB，其中 npz 704.7 MB、GLB 197.2 MB、PLY 184.9 MB。

另有对照任务为 24.6 秒短视频，只切一块，端到端 97.2 秒，显存 7.0 GB，产物体积 190.9 MB。主样例保留帧是它的 5.4 倍，显存只涨 20%，说明分块把显存与视频长度解耦。

与传统流程的对比在同一批 81 帧、同一台工作站上实跑 COLMAP 稀疏重建（SIFT 特征、顺序匹配、增量式光束法平差，相机模型为单一径向畸变）。基线耗时 1595.7 秒，注册 79 张，输出 50 920 个稀疏点，平均重投影误差 0.76 像素，产物 0.76 MB；本文 466.0 秒、处理 81 个唯一帧、12 922 254 个稠密点、1086.8 MB。耗时约为基线的三分之一，输出点数约为基线的 254 倍。两者产物形态不同，可直接比较的是耗时与交付方式：本次基线通过脚本配置相机与匹配策略并导出稀疏点云，本文一次提交即可在浏览器中查看。

复现命令见 `docs/演示脚本.md`，基线与对比图的生成脚本为 `scripts/baseline_extract_frames.py`、`scripts/baseline_colmap.py`、`scripts/fig_compare_pointcloud.py`，中间结果 `baseline_summary.json` 记录四阶段耗时、注册数、点数、重投影误差与 PLY 字节数。

## 测试与开发

```bash
python -m pytest -q
cd frontend
npm ci
npm run check
npm run build
```

测试默认只收集 `tests/`，避免把历史实验当作自动化测试运行。API 测试用真实小型子进程验证状态、取消、进程清理与产物访问；流水线回归检查参数与导出路径，不下载模型也不证明三维质量。前端 `npm run check` 同时执行语法检查与 Node 测试。

当前状态（2026-11）：在 `CUDA_VISIBLE_DEVICES=''` 下运行后端回归 **116 项全部通过**（约 20.5 秒，含 4 项封存基线保护测试），前端 Node 测试 **26 项全部通过**（约 0.2 秒），生产构建成功。覆盖内容包括：不足两帧阻断、全局唯一帧检查、重叠去重计数、证据文件清理后保留、失败阶段记录、回环候选与回退分支、优化异常与非有限结果回退、有界队列与取消、重试关联、列表接口只回 `has_summary`、摘要卡一次性渲染、展开状态在轮询重绘后保持。

前端开发可执行 `npm run dev`，API 代理指向 `http://127.0.0.1:7860`。API 文档为 <http://127.0.0.1:7860/docs>。服务停止时正在运行的任务会中断，重启会恢复历史记录并把仍在进行的任务标记为 interrupted，不会自动继续推理。

## Git 与版本

整理前的工作代码标记为 `archive/midterm-2026-10-29`，结题开发在 `feat/v1-workbench` 分支，主线为 `main`。输入素材、权重、结果、Python 缓存、前端依赖及构建产物均由忽略规则排除，原先误跟踪的字节码已取消跟踪。前端提交源码与 `package-lock.json`，由 `npm ci && npm run build` 复现。

本次清理前另存了仓库历史 bundle、工作区补丁与代码压缩包，位于服务器项目外的 `/home/zimeng/rebuild_drone_agent_backups/20261029-before-workbench/`，快照不含大体积原始数据与历史结果。

按结题整理要求，已删除 `data/result` 与 `experiment/result` 内 27 项旧生成结果，合计 36,433,803,632 字节（约 33.93 GiB），清单保存在外部备份目录的 `cleanup_manifest.json`。原始素材、已有权重与研究脚本保留。

以后清理先预览：

```bash
python scripts/clean_results.py
python scripts/clean_results.py --manifest /tmp/rebuild-results-inventory.json
```

确认清单后再执行 `python scripts/clean_results.py --apply`。该操作删除上述结果目录内的全部生成结果，包括新的工作台结果，不清除上传素材或任务记录，请先下载需要保留的产物。

## 文档

- `docs/结题报告.pdf`：结题报告定稿，本文档「实测结果」一节的数据来源。
- `docs/答辩讲稿.md`：23 页 PPT 的逐页讲稿、时间分配、动作提示、20 问问答预案、现场演示与检查清单。
- `docs/演示脚本.md`：90 秒现场演示流程与兜底、命令行复现、COLMAP 基线复现、证据文件与图表映射、测试命令。

VGGT 上游代码与模型有各自许可，发布或使用时请核对项目及上游许可条款。当前仓库许可见 `LICENSE.txt`。

## 结题封存版本

`v1.0.0` 为结题封存版本。发布包包含已构建的工作台前端、源码、结题报告与实测摘要。安装与资产范围见 [封存说明](docs/ARCHIVE.md)，版本变化见 [CHANGELOG](CHANGELOG.md)。原始素材、模型权重和完整重建结果保留在服务器，未装入发布包。

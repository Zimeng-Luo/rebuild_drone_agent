# v1.0.0 结题封存

封存日期：2026-11-29。此版本对应《无人机大场景三维重建系统研究》的结题实现。

## 文件组织

| 目录或文件 | 内容 |
|---|---|
| `app/`、`frontend/` | 工作台服务端与浏览器界面 |
| `main.py`、`pipeline/`、`src/`、`config/` | 流水线入口、阶段编排、实现与配置 |
| `utils/vggt/` | 项目使用的 VGGT 实现 |
| `scripts/` | 导出、基线、绘图、清理与发布工具 |
| `experiment/` | 保留原命名和导入关系的历史实验，详见目录内说明 |
| `tests/` | 自动化回归测试 |
| `docs/结题报告.pdf` | 用户提供的结题定稿 |
| `docs/archive/` | 历史测量摘要、执行证据、验证环境和检查记录 |
| `VERSION`、`CHANGELOG.md` | 封存版本号与变更记录 |

服务器上的 `data/`、模型权重、`reference/`、虚拟环境与缓存继续保留。Git 源码及 Release 不包含这些大文件。原始视频和模型权重需要另行准备；实测摘要用于查阅历史结果。`LICENSE.txt` 保留 VGGT 许可原文。

## 获取与运行

GitHub 的 Source code 压缩包包含标签对应的已跟踪文件。`aeroscape-v1.0.0-linux.zip` 另含构建完成的 `app/static/`，解压后可直接启动 Web 服务，无需再次运行 Node 构建。

```bash
python -m venv .venv
source .venv/bin/activate
# 先按 PyTorch 官方说明安装匹配驱动的 torch / torchvision
python -m pip install -r requirements.txt
python -m app.server --host 127.0.0.1 --port 7860 --gpu-devices 0
```

目标环境为 Linux、Python 3.10+。验证环境使用 Python 3.10.19、Node 24.14.1、npm 11.11.0，PyTorch 2.9.1+cu130，详见 `archive/environment.json`。固定依赖版本供复现；安装前需确认对应的 Python wheel 与 CUDA 驱动兼容。

从 Git 源码运行时还需构建前端：

```bash
cd frontend
npm ci
npm run check
npm run build
cd ..
```

COLMAP 为可选实验依赖：`python -m pip install -r requirements-baseline.txt`。封存实测使用 pycolmap 4.2.1 的 CPU 稀疏 SfM；复跑命令见 `演示脚本.md`。基线抽帧和重建命令拒绝写入已有输出目录。

## 实测证据

- `pipeline_metrics.json`：主样例总耗时 466.008 秒、阶段耗时、资源峰值、产物体积和导出点数。
- `preprocess_evidence.json`：387 个候选、81 个唯一帧、141 个推理帧次、5 个分块。
- `alignment_evidence.json`：回环候选、约束采用和优化状态。
- `baseline_summary.json`：COLMAP 总耗时 1595.72 秒、79 张注册图像、50920 个稀疏点。

测量沿用原运行环境和原参数。COLMAP 的 CPU 稀疏 SfM 与 VGGT 的 GPU 稠密点云流程分别记录，点数比值表示输出规模。这里保存的是摘要，原始影像与完整点云留在服务器 `data/` 中。

## 打包与校验

提交全部文件并完成前端构建后运行：

```bash
python scripts/build_release.py --ref HEAD --out dist
sha256sum -c dist/aeroscape-v1.0.0-linux.zip.sha256
```

脚本要求已跟踪源码没有未提交修改，输出目录 `dist/` 已忽略。压缩包内部 `RELEASE_MANIFEST.json` 记录提交 SHA、每个文件的字节数和 SHA256。校验文件用于传输后确认发布包未改变。标签 `v1.0.0` 固定本次提交，后续更改使用新版本号。

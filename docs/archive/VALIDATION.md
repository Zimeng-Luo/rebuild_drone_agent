# 封存验证记录

日期：2026-11-29。项目环境与第三方包版本见 `environment.json`。

| 检查 | 命令或范围 | 结果 |
|---|---|---|
| 后端回归 | `CUDA_VISIBLE_DEVICES='' python -m pytest -q` | 116 passed，20.54 秒 |
| 前端检查 | `npm run check` | 语法检查通过，26 项测试通过 |
| 生产构建 | `npm run build` | Vite 7.3.7 构建成功 |
| 前端依赖审计 | `npm audit --json` | 0 项漏洞 |
| Python 语法 | `python -m compileall -q app config pipeline src scripts tests utils main.py` | 通过 |
| 点云对比图复现 | 显式传入主样例目录及 COLMAP 结果目录 | 读取 50920 / 12922254 个点并生成图像，耗时取自两份摘要 |
| 补充回归 | 旧基线目录保护、非法采样率、视频解码不足、COLMAP 输出保护 | 4 项通过，计入后端总数 |

本轮未重跑 GPU 重建或 COLMAP 全流程。`pipeline_metrics.json` 等文件沿用结题实测；本轮检查覆盖封存整理、脚本保护、前端依赖更新与发布打包。

发布包从提交树生成，包含前端构建结果。发布附件 `release-validation.json` 记录打包后的逐文件校验和解压启动检查。

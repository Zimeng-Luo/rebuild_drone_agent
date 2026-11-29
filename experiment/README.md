# 历史实验

此目录保存研究过程中的独立实验，不作为工作台启动入口，也不由 pytest 自动收集。正式入口是根目录的 `main.py` 与 `python -m app.server`。

| 文件 | 用途 |
|---|---|
| `rebuild_chunks_to_glb.py` | 分块重建与 GLB 导出的独立实验 |
| `segformer_mit_b5_video_segmentation.py` | SegFormer 视频语义分割实验 |
| `segformer_mit_b5_ade20k_labels.md` | ADE20K 标签说明 |
| `test1.py` | 重建置信度预测与筛选实验 |
| `test2.py` | 卫星图分割相关实验，复用 test1 的函数 |

历史命名与导入关系保留，便于追溯。实验生成的 `result/`、`output/` 不纳入源码包。基线复现实验已整理到 `scripts/baseline_extract_frames.py` 与 `scripts/baseline_colmap.py`。

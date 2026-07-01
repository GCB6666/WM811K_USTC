# 提交包内容说明

## 已包含

- 主方案和补充方案的 Python 源码；
- 主方案一键复现脚本；
- 增强 CNN 辅助主方案源码和一键复现/断点续跑脚本；
- CNN TTA8、几何伪标签候选、伪标签几何自训练和快速融合搜索脚本；
- 补充方案 Swin + 几何融合一键复现脚本；
- 主实验与补充实验配置；
- 完整中文说明报告；
- 报告插图 PNG/SVG 及可复现生成脚本；
- Python 依赖版本；
- 数据集下载及放置说明；
- 最终指标、分类报告、混淆矩阵、融合参数和训练配置。
- 最终增强融合的指标、分类报告、混淆矩阵和融合参数。

## 未包含

- `LSWMD.pkl` 数据集；
- Swin-Large、DINOv2-Giant 等模型 checkpoint；
- Hugging Face 和 timm 下载缓存；
- optimizer、resume 和 last checkpoint；
- 大体积逐样本预测 CSV；
- CNN 辅助分支 checkpoint、伪标签特征缓存与逐样本预测 CSV；
- 特征缓存、日志、PID 文件及 smoke/debug 输出。

未包含内容均可通过源码重新生成。这样可以将原本约 146 GB 的工作目录整理为适合课程提交的小型源码包。

## 原始项目保护

本提交包通过复制生成，没有删除或覆盖以下原始目录中的文件：

```text
wafer_course_max_macro_v1
final_project_improved
```

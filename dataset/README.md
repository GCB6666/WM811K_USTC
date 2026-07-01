# 数据集放置说明

本提交包不包含 WM-811K/LSWMD 数据文件。

请从公开数据源获取 WM-811K，例如 Kaggle 数据集：

https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map

将旧版 pandas pickle 文件命名为：

```text
LSWMD.pkl
```

并放置到：

```text
wafer_defect_course_submission/dataset/LSWMD.pkl
```

原实验使用的数据文件大小为 2,095,505,977 字节。不同镜像可能采用不同压缩形式；代码已包含旧 pandas pickle 的兼容读取逻辑。

请勿将数据集提交到公开代码仓库，除非其许可证明确允许。

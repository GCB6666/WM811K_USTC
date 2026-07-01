import re

with open('e:/电子书/yan2/神经网络/wafer_defect_course_submission/chapters/wafer_defect_course_report.tex', 'r', encoding='utf-8', errors='ignore') as f:
    lines = f.readlines()

new_text = r'''\chapter{研究背景与任务定义}\label{ux7814ux7a76ux80ccux666fux4e0eux4efbux52a1ux5b9aux4e49}

\section{工程背景与问题定义}\label{ux5de5ux7a0bux80ccux666f}

在半导体制造的电性测试阶段，每个晶圆上的芯粒会被标记为正常或失效，按其物理位置排布即构成晶圆图谱（Wafer Map）。不同制造异常往往会留下特定的空间分布印记：例如中心聚集（\texttt{Center}）可能指向特定设备漂移，而划痕（\texttt{Scratch}）则多源于物理搬运异常。因此，晶圆图谱的自动分类不仅是图像识别任务，更是半导体良率诊断的关键环节。

本项目基于大规模晶圆数据集 WM-811K/LSWMD\cite{wu2015wafermap,nakazawa2018cnn}，完成对晶圆图谱中九类典型空间失效模式的识别。这九种类别及其空间特性详见表~\ref{tab:defect_classes} 与图~\ref{fig:class_schematic}。

\begin{longtable}{lll}
\caption{WM-811K 九种典型晶圆缺陷类别} \label{tab:defect_classes} \\
\toprule
类别标签 & 中文说明 & 典型空间特征 \\
\midrule
\endfirsthead
\toprule
类别标签 & 中文说明 & 典型空间特征 \\
\midrule
\endhead
\bottomrule
\endlastfoot
\texttt{none} & 无明显模式 & 失效点极少或无稳定缺陷结构 \\
\texttt{Center} & 中心型 & 缺陷集中在晶圆中心区域 \\
\texttt{Donut} & 圆环型 & 缺陷形成内外半径之间的环状分布 \\
\texttt{Edge-Loc} & 边缘局部型 & 缺陷集中于晶圆边缘的局部区域 \\
\texttt{Edge-Ring} & 边缘环型 & 缺陷沿晶圆外圈形成较完整的环带 \\
\texttt{Loc} & 局部型 & 缺陷在任意位置形成的局部聚集簇 \\
\texttt{Near-full} & 近全失效型 & 晶圆大部分区域均为失效芯粒 \\
\texttt{Random} & 随机型 & 失效点分散且缺乏规则结构 \\
\texttt{Scratch} & 划痕型 & 缺陷呈现出线状或细长条结构 \\
\end{longtable}

\begin{figure}[ht]
\centering
\includegraphics[width=0.88\textwidth,height=0.50\textheight,keepaspectratio]{figures/fig02_class_schematic.png}
\caption{九类晶圆图谱的空间模式示意。颜色区分了三元离散状态：黑色为晶圆外区域，蓝色为正常芯粒，红色为失效芯粒。}\label{fig:class_schematic}
\end{figure}

\section{数据特性与研究挑战}\label{ux6570ux636eux7279ux6027ux4e0eux7814ux7a76ux6311ux6218}

不同于普通的连续 RGB 图像，WM-811K 中的每张晶圆图由三元离散矩阵表示（0：外围，1：正常，2：失效）。这种离散特性决定了分类模型的判断依据主要依赖失效芯粒的空间拓扑、连通性及几何分布。此外，同批次晶圆通常具有相似的版图尺寸与工艺背景；若在划分数据集时不加隔离，模型极易利用“批次捷径”而非真实的缺陷特征进行分类，导致虚高且不可靠的泛化评估。

当前文献往往偏重模型整体准确率的提升，却忽视了少数类别（如 \texttt{Donut} 等）的识别瓶颈，亦未对“批次泄漏（Batch Leakage）”隐患予以充分警惕。为此，本项目不仅致力于优化单一分类精度，更核心的目标在于：在严格排除批次泄漏的划分协议下，通过挖掘几何先验与深度特征的互补优势，构建一套兼顾少数类性能、可信泛化与可解释性的晶圆缺陷分类方案。

'''

with open('e:/电子书/yan2/神经网络/wafer_defect_course_submission/chapters/wafer_defect_course_report.tex', 'w', encoding='utf-8') as f:
    f.write(new_text)
    f.writelines(lines[109:])

import re

with open('chapters/wafer_defect_course_report.tex', 'r', encoding='utf-8') as f:
    content = f.read()

# Define the new chapters and their corresponding sections
# 1 -> stays Chapter 1
# 2,3,4 -> Chapter 2
# 5..11 -> Chapter 3
# 12..15 -> Chapter 4
# 16..17 -> Chapter 5
# 19 -> Chapter 6
# 18 -> Appendix A

content = content.replace(r'\chapter{数据集分析}', r'\chapter{数据集分析与实验设置}' + '\n' + r'\section{数据集分析}')
content = content.replace(r'\chapter{严格实验协议}', r'\section{严格实验协议}')
content = content.replace(r'\chapter{评价指标}', r'\section{评价指标}')

content = content.replace(r'\chapter{系统总体结构}', r'\chapter{系统方法与实现}' + '\n' + r'\section{系统总体结构}')
content = content.replace(r'\chapter{输入预处理与数据增强}', r'\section{输入预处理与数据增强}')
content = content.replace(r'\chapter{Swin-Large 深度学习分支}', r'\section{Swin-Large 深度学习分支}')
content = content.replace(r'\chapter{轻量 WaferCNN 与 TTA8 概率源}', r'\section{轻量 WaferCNN 与 TTA8 概率源}')
content = content.replace(r'\chapter{77 维晶圆几何特征}', r'\section{77 维晶圆几何特征}')
content = content.replace(r'\chapter{几何分类器}', r'\section{几何分类器}')
content = content.replace(r'\chapter{概率融合与决策校准}', r'\section{概率融合与决策校准}')

content = content.replace(r'\chapter{实验结果}', r'\chapter{实验结果与分析}' + '\n' + r'\section{实验结果}')
content = content.replace(r'\chapter{混淆矩阵与错误分析}', r'\section{混淆矩阵与错误分析}')
content = content.replace(r'\chapter{方法有效性分析}', r'\section{方法有效性分析}')
content = content.replace(r'\chapter{补充展示：官方划分下的大模型全量微调}', r'\section{补充展示：官方划分下的大模型全量微调}')

content = content.replace(r'\chapter{项目创新点、研究价值与局限性}', r'\chapter{讨论}' + '\n' + r'\section{项目创新点、研究价值与局限性}')
content = content.replace(r'\chapter{后续研究与改进方向}', r'\section{后续研究与改进方向}')

# Extract chapter 18 (Appendix) and chapter 19 (Chapter 6)
# We need to swap them!
idx_app = content.find(r'\chapter{可复现性说明与关键结果文件}')
idx_sum = content.find(r'\chapter{项目工作总结}')

if idx_app != -1 and idx_sum != -1:
    part1 = content[:idx_app]
    part2 = content[idx_app:idx_sum]  # This is the appendix content
    part3 = content[idx_sum:]         # This is the chapter 19 content
    
    # Actually, inside part3, there are sections "成员分工" and "项目总结".
    # Since the user wanted 6.1 and 6.2, we should ensure they are \section{}
    part3 = part3.replace('成员分工。', r'\section{成员分工}')
    part3 = part3.replace('项目总结。', r'\section{项目总结}')
    
    # We swap part2 and part3, and prepend \appendix to part2
    new_content = part1 + part3 + '\n\n\\appendix\n' + part2
    
    with open('chapters/wafer_defect_course_report.tex', 'w', encoding='utf-8') as f:
        f.write(new_content)
    print("Restructured successfully.")
else:
    print("Could not find the chapters to swap.")

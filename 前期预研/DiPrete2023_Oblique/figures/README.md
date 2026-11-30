# 斜切版实验图件

## 申报书图件

| 编号 | 内容 | PDF |
| --- | --- | --- |
| F01 | 简单、中等、复杂三个 45° 斜置构型，展示边界、约束三角剖分和图节点 | [F01](application/F01_斜置几何与图表征.pdf) |
| F02 | 两例纯 SAC 主动斜切和一例规则回退，展示斜切前后以及最终分区 | [F02](application/F02_斜切过程与最终分块.pdf) |
| F03 | 三种子训练回报、验证回报和四边形占比，以及独立测试两种方式的比较 | [F03](application/F03_训练与斜切性能.pdf) |

## 附图与完整图集

| 编号 | 内容 | PDF |
| --- | --- | --- |
| F04 | F02 中三个构型在同一模型下启用或关闭回退的配对结果 | [F04](supplementary/F04_不同难度分块对比.pdf) |
| F05 | 独立测试最终几何块的轴对齐包围盒宽高比分布 | [F05](supplementary/F05_几何块宽高比分布.pdf) |
| F06 | 决策步数和回退前原始切割提议无效率 | [F06](supplementary/F06_步数与无效提议率.pdf) |
| F07 | Actor、双 Critic 和值网络的训练损失 | [F07](supplementary/F07_训练损失.pdf) |
| F08 | L、T、U、十字、阶梯、Z 形及各自的 45° 斜置版 | [F08](supplementary/F08_典型几何.pdf) |
| F09a | 新测试集，固定第 2,000 轮检查点 | [F09a](supplementary/F09a_新测试集_第2000轮.pdf) |
| F09b | 新测试集，验证回报最佳检查点 | [F09b](supplementary/F09b_新测试集_验证最佳.pdf) |
| F09c | 原测试集，验证回报最佳检查点 | [F09c](supplementary/F09c_原测试集_验证最佳.pdf) |

F01–F07 同时提供 320 DPI PNG 和 SVG。F08–F09 各页的 PNG、SVG 和样本清单位于同名子目录。图集每行显示相同几何、检查点和坐标比例下的两个结果。F02 中橙色虚线与圆点表示策略提议，紫色点划线与菱形表示规则替换。

从斜切版项目根目录重建典型构型记录与图件。

```powershell
python plot_scripts/evaluate_typical.py
python plot_scripts/plot_oblique.py
python analysis/report.py
```

曲线使用原始日志，阴影与误差线表示三种子的样本标准差。训练回报与损失的平滑线使用完整的 100 轮窗口。F08 单独用于展示手工构型，独立测试汇总来自 F09 所列测试记录。

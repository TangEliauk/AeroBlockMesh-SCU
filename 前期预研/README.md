# 前期预研

## 横纵切分与多方向切分对照

[前期预研实验验证](experiments/preliminary_validation/README.md) 比较使用 0°／90° 的横纵切分策略和使用 0°／90°／45°／135° 的四方向策略。两组使用相同的三个种子、固定第 2,000 轮检查点和冻结留出集，共完成 360 次测试。

- [实验报告](experiments/preliminary_validation/reports/多方向自动分块强化学习模型前期预研实验报告.md)
- [总体对照](experiments/preliminary_validation/tables/表A_总体性能对比.md) · [跨构型结果](experiments/preliminary_validation/tables/表B_跨构型泛化对比.md) · [四方向详情](experiments/preliminary_validation/tables/表C_多方向模型详细结果.md)
- [典型分块图](experiments/preliminary_validation/figures/图17_典型几何构型自主斜切与分块效果对比.pdf) · [逐例数据](experiments/preliminary_validation/results/heldout/case_metrics.csv) · [复现说明](experiments/preliminary_validation/README.md)

## 斜切扩展原实验

[DiPrete 斜切版](DiPrete2023_Oblique/README.md) 记录二维合成几何上的横切、纵切和 45°／135° 斜切实验。

- [实验报告](DiPrete2023_Oblique/斜切正式对照报告.md) 说明三个种子各训练 2,000 轮的完整分块结果。
- [图件索引](DiPrete2023_Oblique/figures/README.md) 包含申报书图件和完整配对图集。
- [训练日志](DiPrete2023_Oblique/results/training_metrics.csv) · [固定第 2,000 轮的独立测试](DiPrete2023_Oblique/results/formal_oblique/episode_2000/case_metrics.csv) · [逐角度动作统计](DiPrete2023_Oblique/results/formal_oblique/episode_2000/angle_metrics.csv)

模型检查点与完整 ZIP 单独归档。项目目录提供训练代码、固定几何数据、原始日志和完整推理轨迹。

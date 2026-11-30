# DiPrete 二维自动分块的斜切扩展

几何切割通过指定边界点作贯穿区域的直线。角度从全局 X 轴逆时针计，按 180° 取模。手工入口接受任意有限角度，SAC 从配置的离散角度中选取动作。默认的动作编号为 0 → 0°，1 → 90°，2 → 45°，3 → 135°。

## 运行示例

在本目录运行。环境沿用预研版的 Python 3.12、PyTorch、PyG、Triangle 和 Shapely 依赖，参见 [requirements.txt](src/requirements.txt)。

```powershell
python src/cut_demo.py --angle 45 --plot results/oblique_demo.png
python src/test_oblique.py
```

示例为一个斜置 L 形。45° 或 135° 的一条切割线能将它切成两个四边形。测试枚举了该构型所有模型顶点的横切、纵切，确认这两个方向无法一步得到两个四边形。

使用自己的几何时，将外环顶点作为二维 JSON 数组保存，或使用包含 `coordinates` 字段的 JSON 对象。输入为一个有效、无孔的平面多边形。以下命令指定边界点和任意角度，结果坐标及覆盖误差写入 JSON。

```powershell
python src/cut_demo.py --input shape.json --vertex 2.25 2.25 --angle 23 --output results/custom_cut.json
```

## 自动分块

```powershell
python src/protocol.py
python src/train.py --phase smoke --seed 42 --device cuda
python src/evaluate.py --smoke-seed 42 --device cuda
```

- 调整 [实验配置](configs/experiment.json) 中的 `training.action_angles` 可以增减候选方向。Actor、两个 Critic、经验回放、环境和规则回退统一使用这个顺序。角度列表和顺序会随训练检查点保存。变更列表后需要重新训练。
- 训练数据为每个轴对齐构型保留原版本，再加入一个 45° 斜置版本。斜置使用 `0.75 × (x−y, x+y)` 并平移，使整数坐标、斜边和边中点能精确表示。同一个基础构型的两个版本始终留在同一划分。自定义其他角度时可相应调整训练构型的方向分布。
- 几何切割检查有效性、区域覆盖和面积守恒，评估历史记录原始提议和实际执行的角度。保留原实验的轴对齐包围盒宽高比及奖励定义。旋转后，同一几何块的包围盒宽高比可能变化。
- 45° 和 135° 使用精确的斜向坐标变换，避免边界点的三角函数舍入。规则方向的三角剖分限制细化规模，一般浮点斜边使用无面积细化的约束三角剖分。
- 本目录中的冒烟训练和推理用于验证四动作流程。旧双动作检查点需使用原实验目录的代码。

## 实测验证

- 斜置 L 形经 45° 一刀分成两个四边形，区域覆盖误差与重叠面积均为 0。[示例图](results/oblique_demo.png) · [几何坐标](results/oblique_demo.json)
- 修复后的几何代码通过 4,224 次角度提议检查和 12 例使用 23°／113° 的连续切割检查。
- 种子 42 完成 100 轮训练和重载，经验回放中记录到 65 次有效 45° 切割和 190 次有效 135° 切割。测试中的规则辅助推理实际执行了这两个斜切方向。纯 SAC 的确定性推理完成 7/60 例，有效动作仍为横切和纵切。[冒烟测试结果](results/smoke_seed_42/evaluation_metrics.csv)

## 三种子正式对照

[斜切正式对照报告](斜切正式对照报告.md) 比较相同检查点在纯 SAC 和规则回退模式下的执行轨迹。另用生成种子 20261130 冻结 30 个新几何家族及其斜置版本；原测试集保留作经验对照。训练只使用原有训练和验证划分。

[F01–F09 图件索引](figures/README.md) 提供申报书插图、训练与性能附图，以及按测试集和检查点分开的完整分块图集。

在新的运行副本中，使用既有数据执行下列命令。正式训练也可按三个种子分别启动，然后按种子并行执行对照推理。

```powershell
python analysis/freeze_holdout.py
python src/train.py --phase formal --device cuda
python src/train.py --phase consolidate
python analysis/compare.py --device cuda
python analysis/compare.py --consolidate
python analysis/compare.py --final-episode --device cuda
python analysis/compare.py --final-episode --consolidate
python analysis/report.py
```

对照数据保存在 `results/formal_oblique`。`angle_metrics.csv` 逐角度区分策略提议、有效策略斜切及有效规则替换，`paired_metrics.csv` 保留同种子同构型的前后对照。正式脚本复核模型轮次、验证选择、数据哈希与规则介入前的轨迹。

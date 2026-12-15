```
大致过了一下论文，这个方法的好处是不用费心费力地先找个物理模拟器去获得ground truth数据，而是直接把物理模拟中的最小化增量势作为网络要学习的loss。
只要准备初始合法状态以及实现势能解析公式和梯度。


NeDO 这种训练思路的核心出处就是其论文/项目页的明确表述：“trained fully unsupervised, without a teacher solver or simulation data: the incremental potential itself is the training loss.” 也就是不先跑传统物理求解器生成 ground truth，而是直接把隐式欧拉离散下的**增量势能（incremental potential）**作为训练目标。

思想来源 / 学术脉络
隐式积分与变分形式 Implicit Euler 的每一步等价于最小化增量势能 $\arg\min_x E(x)$。传统数值求解器（Newton、VBD、IPC 等）是在求这个最小值。NeDO 把“求解这个最小化问题”的过程本身做成可学习的迭代更新器，因此不需要知道最优解是什么，只要把 $E(x)$ 降下去即可。
可微物理 / 可微仿真（Differentiable Physics / Differentiable Simulation） 把物理能量和梯度写成可微计算图（NeDO 里由 Warp/Triton 内核算解析梯度，再用 torch.autograd.Function 接回 PyTorch），对展开的优化迭代反传。类似脉络包括 DiffTaichi、ChainQueen、Warp-based differentiable simulation、Nimble/Dojo 等。
物理信息 / 能量约束训练（Physics-Informed / Energy-Based Learning） 与 PINN 用 PDE 残差作 loss 类似，NeDO 用物理增量势能残差作 loss；属于 “physics-informed” 或 “physics-supervised/weakly supervised” 学习，而不是数据标签监督。
学习优化器 / 学会优化（Learning to Optimize, L2O）与展开优化（Unrolled Optimization） 网络输出的是每一步迭代的顶点更新，结构上类似 Andrychowicz 等人的 learned optimizer、元学习中的 unrolled optimization；只是这里的被优化对象是物理势能，且网络是 mesh graph 上的局部更新器。
自监督 / 无监督学习（Self-Supervised / Unsupervised Learning） 训练数据只提供几何、动作、材料、初始状态和边界条件（SMPL 动作驱动、LBS 初始服装等），不提供目标轨迹或标签；监督信号完全由物理方程自身产生。
专业名词
可以称为：

Self-supervised differentiable physics training（自监督可微物理训练）
Unsupervised physics-informed / energy-based learning（无监督物理信息 / 能量驱动学习）
Learned iterative solver / learned optimization for implicit time integration（面向隐式时间积分的学习型迭代求解器 / 学习优化器）
Unrolled optimization training（展开优化训练）
Differentiable simulation / physics-constrained training（可微仿真 / 物理约束训练）
严格说它不是纯“无监督”里的聚类/生成模型意义，而是以物理增量势能为损失、不需要 ground-truth 轨迹的自监督/物理约束训练。与“先跑 teacher solver 再监督蒸馏”的区别在于：NeDO 直接优化物理目标本身，因此可以泛化到未见过的材料、网格、接触和能量形式，且每个迭代步都有明确的物理残差可度量。
```


# VRPTW Solvers

在统一 Solomon 算例、距离口径和独立校验器下，比较 **精确混合整数规划（MIP）、C++ 自适应大邻域搜索（ALNS）和 RouteFinder 学习型求解器**的解质量、求解时间与适用规模。

项目包含 Python／C++ ALNS、Gurobi 弧流模型、OR-Tools 基线、RouteFinder RF-TE 推理适配、多种子实验和可视化。所有方法统一输出 `Solution(routes, method, meta)`，最终可行性与目标值均由独立 checker 重算。

> **结果范围**：当前正式实验使用代表性 Solomon 算例，不是完整 56 算例的全基准评测。算例文本及 25／50／100 客户的同口径 BKS 已齐备；每项实验的具体覆盖范围见[结果汇总](docs/RESULTS.md)。

## 关键结果

- **精确求解**：在 C101、C201、R101、R201、RC101、RC201 的 25／50 客户截断实例上，Gurobi 以 120 秒为预算，**12/12 次均证明最优且达到 BKS**。
- **C++ ALNS**：在 C101、R101、RC101 的 50 客户实例上，以 `full` 配置运行 10 秒、5 个种子，**15/15 次达到 BKS**；每秒迭代数为 Python 参照实现的 **289.94–456.67 倍**。
- **100 客户表现**：同一批三个算例、10 秒、5 个种子下，C++ ALNS 在 C101 的平均 gap 为 **0.000%**，R101 为 **0.164%**，RC101 为 **1.227%**。
- **学习型求解器对比**：RouteFinder 预热后的正式推理时间为 **0.111–0.496 秒**，12 次正式推理中 **10 次可行**；在本次 6 个算例—规模组合中，等时间 C++ ALNS 均取得更低平均 gap 或唯一可行解。

这些数字只对应各自实验设置。C++ 的加速比是**相同时间预算下的迭代吞吐之比**，不是达到相同解质量的耗时比。

### 主结果摘要

| 实验 | 设置 | 主要结果 |
|---|---|---|
| MIP baseline | 6 算例 × n=25／50，120 秒 | 12/12 证明最优，平均 gap 0% |
| OR-Tools baseline | 同上 | 24 次运行全部可行；n=50 平均 gap 0.258% |
| Python／C++ ALNS | 3 算例，n=50，10 秒，5 seeds | C++ 15/15 达 BKS；Python 平均 gap 分别为 0.000%／0.126%／0.542% |
| ALNS 消融 | 3 算例，n=25，6 配置，10 秒，5 seeds | 90/90 可行且均达 BKS；小规模质量指标已饱和 |
| RouteFinder／C++ ALNS | 3 算例，n=50／100，greedy／dihedral8 | RouteFinder 10/12 可行；等时间 ALNS 在全部 6 组中质量更高或唯一可行 |

完整的逐实验表格、均值口径和结果文件索引见 **[docs/RESULTS.md](docs/RESULTS.md)**。

## 问题与统一口径

带时间窗的车辆路径问题（VRPTW）要求从单一仓库派出一队同质车辆，每个客户恰好服务一次，并满足：

- 每条路线的累计需求不超过车辆容量；
- 客户在各自时间窗内开始服务，早到需要等待，晚到不可行；
- 车辆按仓库截止时间返回；
- 使用车辆数不超过车队上限；
- 本项目最小化总行驶距离，不额外惩罚车辆数。

行驶时间等于距离。距离矩阵支持两种口径：

- `truncate1`：欧氏距离**截断**到一位小数，是本文所有主实验的口径；
- `double`：保留双精度欧氏距离。

gap 只与同实例、同规模、同距离口径的 BKS 比较：

```math
\operatorname{gap}=\frac{\operatorname{obj}-\operatorname{BKS}}{\operatorname{BKS}}\times 100\%.
```

checker 独立于所有求解器，检查客户缺失／重复、空路线、车辆数、容量、客户时间窗和仓库返回时间。求解器内部目标只用于搜索，CSV 中的目标值由 checker 在原始尺度实例上重算。

## 精确模型

采用两下标弧流模型。客户集合为 $C=\{1,\ldots,n\}$，仓库拆成出发点 0 和返回点 $n+1$。二元变量 $x_{ij}$ 表示是否经过弧 $(i,j)$，$t_i$ 为服务开始时刻，$u_i$ 为服务客户后的累计载重。

```math
\min \sum_{(i,j)\in A} c_{ij}x_{ij}
```

满足：

```math
\sum_j x_{ij}=1,\quad \sum_i x_{ij}=1 \qquad \forall i\in C,
```

```math
\sum_j x_{0j}\le K,
```

```math
t_j\ge t_i+s_i+c_{ij}-M_{ij}(1-x_{ij}) \qquad \forall(i,j)\in A,
```

```math
a_i\le t_i\le b_i,
```

```math
u_j\ge u_i+q_j-Q(1-x_{ij}),\qquad q_i\le u_i\le Q.
```

时间传递约束同时防止不含仓库的客户子回路。逐弧 big-M 取为：

```math
M_{ij}=\max\{0,b_i+s_i+c_{ij}-a_j\}.
```

建模前删除不可能出现在可行解中的弧：最早到达仍错过下一客户时间窗、两个客户需求必然超载，或服务下一客户后立即返回仍错过仓库截止时间。该设计减少变量和约束，并避免使用过大的统一 big-M；当前实验没有单独测量预处理带来的加速，因此不声称相应提速数字。

## 启发式与学习型方法

### Python／C++ ALNS

每轮从当前解移除一批客户，再将其可行地插回；保留独立的当前解与历史最优解。

| 类型 | 算子 |
|---|---|
| 破坏 | 随机移除、最差移除、Shaw 相关性移除、路线移除 |
| 修复 | 贪心插入、regret-2、regret-3 |

- `full` 配置使用 4 种破坏和 3 种修复算子，破坏／修复权重分别通过轮盘赌选择。
- 每 50 次迭代为一个 segment；新全局最优、改善当前解、其他接受和拒绝分别计 3／2／1／0 分。
- 权重按 `0.9 × 旧权重 + 0.1 × 段均分` 更新。
- 模拟退火初始温度使比初始解差 5% 的解以 50% 概率被接受，随后按已用时间线性降温。
- `improve_only` 仅接受严格改善；`equal_weight` 关闭自适应权重，用于消融。

C++17 实现通过 pybind11 暴露单一 `solve()` 接口，搜索期间释放 GIL。`Route` 缓存载重、距离、前向 earliest 和后向 latest；**单个插入候选的容量、时间窗与增量距离判断为 O(1)**，实际插入后只更新受影响路线。Debug 构建用完整路线模拟交叉检查增量逻辑，Release 使用 `-O3`。

C++ 直接接收 Python `Instance.c`，不会在原生层重算距离，因此保持 `truncate1`／`double` 口径一致。纯计时模式按墙钟停止，同种子严格复现测试使用固定迭代模式；不同机器上的计时迭代数不必相同。

### OR-Tools

使用 `PARALLEL_CHEAPEST_INSERTION` 构造初始解并进行局部搜索。baseline 中 12 次运行有 9 次的最后改进不晚于 0.5 秒，而求解器仍消耗较长时间预算，说明这些实验的主要观察点是初始构造后搜索改进有限，而非把总运行时间误作首次达到最好解的时间。

### RouteFinder RF-TE

- 固定 RouteFinder v0.4.0 和兼容的 RL4CO／PyTorch 依赖，只做官方预训练 checkpoint 推理，不包含训练或 ALNS 热启动。
- 支持 greedy 与 dihedral8 增强解码；增强候选按模型 reward 选择。
- 坐标与全部时间量除以同一尺度，需求除以车辆容量。
- 模型根据连续欧氏距离决策，项目 checker 仍按 `truncate1` 重算最终目标。
- 模型加载和每种 batch 形状的预热不计入 runtime；输入转换、推理、增强选择与路线还原计入。
- 当前 MTVRP 输入没有表达 Solomon 最大车队规模。C101-100 的两种解码分别使用 45／46 辆车，超过上限 25，因而保留为不可行，不放宽 checker。

## 安装与复现

### 环境

- Python 3.12+ 与 [uv](https://docs.astral.sh/uv/)
- CMake 3.18+、支持 C++17 的编译器
- MIP 实验需要 Gurobi 与可用 license；不运行 MIP 时可使用其余方法
- RouteFinder 实验需要可选 PyTorch 依赖及官方 RF-TE checkpoint；GPU 非必需，但正式对比使用 GPU

安装基础与开发依赖，同时构建 C++ 扩展：

```bash
uv sync --group dev
uv run pytest -q
```

### 运行一个算例

```bash
uv run python experiments/run.py \
  --n 25 \
  --instances c101 \
  --methods mip ortools alns alns_cpp \
  --alns-config full \
  --time-limit 10 \
  --seed 42 \
  --plot routes timeline convergence \
  --tag quickstart
```

输出：

```text
results/quickstart.csv
results/quickstart.meta.json
results/solutions/quickstart/*.json
results/plots/quickstart/*.png
```

不指定 `--plot` 时不画图。实验输出默认被 `.gitignore` 排除。

### 复现现有实验

MIP／OR-Tools baseline：

```bash
uv run python experiments/run.py \
  --n 25 50 \
  --instances c101 c201 r101 r201 rc101 rc201 \
  --methods mip ortools \
  --time-limit 120 \
  --plot routes \
  --tag baseline
```

Python ALNS 消融：

```bash
uv run python experiments/ablate_alns.py \
  --n 25 \
  --instances c101 r101 rc101 \
  --configs baseline full no_shaw no_regret equal_weight improve_only \
  --seeds 42 43 44 45 46 \
  --time-limit 10 \
  --tag alns_ablation
```

Python／C++ ALNS 配对：

```bash
uv run python experiments/compare_alns.py \
  --n 50 \
  --instances c101 r101 rc101 \
  --methods alns alns_cpp \
  --configs full \
  --seeds 42 43 44 45 46 \
  --time-limit 10 \
  --tag step3_alns_compare
```

RouteFinder 可选依赖与正式配对实验：

```bash
uv sync --group dev --extra routefinder

# 先将官方 RF-TE checkpoint 放到：
# checkpoints/50/rf-transformer.ckpt
# checkpoints/100/rf-transformer.ckpt

uv run python experiments/compare_routefinder.py \
  --checkpoint-template 'checkpoints/{n}/rf-transformer.ckpt' \
  --n 50 100 \
  --instances c101 r101 rc101 \
  --decodes greedy dihedral8 \
  --seeds 42 43 44 45 46 \
  --full-time-limit 10 \
  --device auto \
  --tag step4_routefinder_n50_n100
```

RouteFinder 每个规模和 decode 会在首个算例上预热一次；预热不写 CSV、不参与 matched 时间预算。

### 实验机器与可复现性边界

现有结果记录为 Linux WSL2、Python 3.12.3；RouteFinder 正式实验使用 RTX 4060 Laptop GPU。原始元数据未记录具体 CPU 型号，因此本文不补写该信息。随机算法报告 5 个种子的均值；RouteFinder 每个算例／decode 为一次确定性推理。不同硬件和软件版本可能影响时间与纯计时模式的迭代数。

## 仓库结构

```text
vrptw-solvers/
├── data/
│   ├── solomon/             # 56 个 Solomon 算例
│   └── bks.csv              # 25／50／100 客户的 truncate1 BKS
├── vrptw/                   # 数据、checker、MIP、ALNS、RouteFinder、绘图
├── cpp/                     # C++17 ALNS 核心
├── experiments/             # 统一运行、消融、配对和 BKS 验证脚本
├── tests/                   # Python／C++／适配层／实验统计测试
├── docs/RESULTS.md          # 当前结果的完整汇总与口径
├── CMakeLists.txt           # pybind11 原生模块构建
└── pyproject.toml           # uv 与 scikit-build-core 配置
```

## 局限与后续

- 当前质量结论覆盖少量代表算例，不能外推为完整 Solomon 56 算例统计。
- n=25 消融中所有配置都达到 BKS，不能据此证明新增算子提高最终质量，也不能断言它们无效；需要在更大规模和更严格预算下继续比较。
- RouteFinder 的不可行与较大 gap 反映当前零样本适配和分布偏移，不等于学习求解器普遍无效。
- 当前模型是静态、确定性 VRPTW；未实现动态订单、软时间窗、多仓库、取送配对或学习模型热启动。
- 两下标弧流 MIP 用于中小规模精确基准；大规模精确求解可考虑集合划分、列生成与 branch-and-price，本项目未实现这些方法。
- 后续完整基准可统一扩展至 56 算例、10 个种子和 10／60 秒预算，并增加 n=50／100 消融。

## 参考资料

- Solomon, M. M. (1987). *Algorithms for the Vehicle Routing and Scheduling Problems with Time Window Constraints*. Operations Research, 35(2).
- Ropke, S., & Pisinger, D. (2006). *An Adaptive Large Neighborhood Search Heuristic for the Pickup and Delivery Problem with Time Windows*. Transportation Science, 40(4).
- [RouteFinder v0.4.0](https://github.com/ai4co/routefinder/tree/v0.4.0)
- [RL4CO v0.6.0](https://github.com/ai4co/rl4co/tree/v0.6.0)

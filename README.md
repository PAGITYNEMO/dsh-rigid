# dsh-rigid 0.2.0 · 一阶约束/秩核

**3D 杆系（点云）上等式约束的 Jacobian 秩 / 无穷小自由度 / 数值可行性工具。** 一个工具 `rigid`，三个 op：`analyze` / `solve` / `core`。

> 名字里的“刚度核”是 0.1.x 的旧称。这里**没有**能量、材料刚度矩阵、Hessian、切线刚度或二阶稳定性
> （见[边界](#边界)）；它算的是**一阶线性化**：约束残差 + 解析 Jacobian 的 SVD rank、零空间、左右零空间维数，
> 再加上多起点最小二乘可行性与一个数值冲突核。除了“算出来的”这些数，没有别的。

## 安装（从 GitHub）

要求 DSH `0.3.0-rc.2` 或兼容的 `0.3.x`，以及带 NumPy、SciPy 的 Python 3
（在 Windows / Python 3.11.3 / NumPy 2.4.4 / SciPy 1.17.1 上验证）：

```powershell
python -m pip install -r requirements.txt
dsh plugin --profile desktop add github:PAGITYNEMO/dsh-rigid
```

也可以在 **插件 → 添加插件** 中输入 `https://github.com/PAGITYNEMO/dsh-rigid`，
安装后点**立即启用**。若 DSH 默认找到的 Python 未安装这些包，把启动 DSH 环境中的
`DSH_RIGID_PYTHON` 设为该解释器的绝对路径。也可克隆仓库后用 DSH 插件页从本地目录安装，
或向代理请求 `plugin_manager action=install_bundle target="<绝对路径>"`。

## 它算什么

模型：

```json
{
  "points": {"A": [0,0,0], "B": [3,0,0], "C": [0,4,0]},
  "fixed": ["A", "B"],
  "constraints": [
    {"id": "ab", "type": "distance", "a": "A", "b": "B", "value": 3},
    {"id": "ac", "type": "distance", "a": "A", "b": "C", "value": 4},
    {"id": "bc", "type": "distance", "a": "B", "b": "C", "value": 5},
    {"id": "ang", "type": "angle", "a": "B", "b": "A", "c": "C", "value": 90}
  ]
}
```

- `points`：点 → `[x,y,z]`。自由点每个 3 个变量；`fixed` 的点没有变量（坐标固定）。
- `fixed`：点名字数组（固定在初始坐标），或 `{name:[x,y,z]}` 覆盖坐标。
- 约束（全部是等式）：

| type | fields | 残差（每行），以及单位 |
|---|---|---|
| `distance` | `a,b,value`（`value > 0`） | `‖p_a−p_b‖ − value`；length |
| `coincident` | `a,b` | `p_a − p_b`（**3 行**）；length。`distance value=0` 被拒绝，请用这个 |
| `angle` | `a,b,c,value` | `atan2(‖u×v‖, u·v) − θ0`，顶点 `b`，`u=p_a−p_b`, `v=p_c−p_b`；**弧度**；`value` 是角度制（`0<value<180`） |
| `coplanar` | `points:[a,b,c,d]` | D 相对基三角形 ABC 的**离面仰角**（弧度，带符号）：`w=p_d−(p_a+p_b+p_c)/3`，`n=(p_b−p_a)×(p_c−p_a)`，`θ=atan2(w·n, |n|·|w−((w·n)/|n|²)n|) ∈ [−π/2,π/2]`；共面 ⇔ 0 |
| `plane` | `point,origin,normal` | `n̂·(p−origin)`；length |
| `position` | `point,value:[x,y,z]` | `p − value`（3 行）；length |
| `rigid` | `points:[...]` | 该组所有两两距离固定为初始距离（`k(k−1)/2` 行）；length。`rigid_body` 是别名 |

**残差单位是混合的**：length / 弧度。`tolerance`（默认 `1e-6`）是这些混合单位下的**同一个绝对阈值**，
不是统一的几何误差界：`angle` 和 `coplanar` 上都是弧度（`1e-6 rad ≈ 5.7e-5°`）；长度类上是模型单位。
每条约束的 `unit` 会随结果返回（`coplanar` 的 `unit` 也是 `"radian"`）。

`angle` 的残差是**角度差**而不是 `cosθ−cosθ0`：近共线时梯度不消失（量级 `1/ru`），
所以目标角在 0°/180° 附近不会变“松”。**恰好共线**（θ=0 或 180°）时该残差不可微：`evaluate` 返回一个确定的
非零次梯度，`analyze` 标 `singular_configuration:true` 并在 `warnings` 里说明“此处的 rank/dof 只是约定”。
`coplanar` 的残差是**尺度无关的离面角**（0.2.0 最初用 det/四点中位距离³，独立复核发现“远点自己就是第 4 个点”时
仍会被摊小：`D=(900,0,90)` 离面 5.71° 却 `residual=9.7e-7` → 已修）。现在：

- `w` 从基三角形**质心**出发，`θ` 是带符号的离面仰角（弧度）；整体平移、均匀缩放、无关点都不改变它。
  `D=(900,0,90)` → θ≈0.0997 rad → `consistent=false`；`D=(900,0,0)` → 0；`D=(1e6,0,1e5)` → 0.09967 rad。
- 取 `θ` 本身而不是 `sinθ`、且 `w` 从**质心**（不是 `p_d−p_a`）出发，是为了让最常见的单位正四面体
  `D=(0,0,1)` 保持正则点（θ≈1.13029 rad）。`p_d−p_a` 在那里恰好垂直于底面（θ=π/2 极值，`sinθ` 梯度为 0），
  会把控制例误报成退化零行。
- 退化（基三角形共线/塌缩、D 正好在质心 `|w|=0`、或 w 垂直底面 `cosθ→0`）时该行梯度为 0，
  由 `degenerate_rows` 计数并标 `singular_configuration:true`。

## 输出怎么读（`analyze`）

```text
consistent=true; variables=3; equations=3; Jacobian rank=2; dof=1; self_stress_dim=0; residual max=0 rms=0
nullity: left_null_dim=1; zero_rows=1 (structural, all touched points fixed); degenerate_rows=0; rank_tolerance=8.70346e-16 (default)
verdict: mechanism — 1 infinitesimal DOF at this configuration
...
```

- `dof = variables − rank(J)`：**当前构型处**一阶可行切空间维数（无穷小机构数）；默认包含整体刚体运动，除非 `fixed` 锚点去掉它。
- 点字段：`variables` = 3×自由点数；`free_point_count` / `fixed_point_count` 是数量；`free_points` / `fixed_points` 是**名字数组**（按 `model.points` 顺序）。`solve` 顶层的 `free_points` 同样是名字数组（不再被 analysis 的 int 覆盖），并有全精度 `x`（长度 = variables，按 `free_points` 顺序）。
- `left_null_dim = equations − rank(J)`：左零空间维数（所有线性相关的行）。
- `zero_rows` = **结构零行**的**条数**——该行涉及的点全部被固定，所以这行对任何 x 都恒为 0（典型：两个固定点之间的 `distance`；锚定 `rigid` 里的固定-固定对）。`zero_row_indices` 是 0 基的全局**行号**列表；`zero_row_constraint_ids` 是这些行所属的**约束 id**（去重）列表；`zero_row_ids` 是旧名，**等于 `zero_row_constraint_ids`，不是行号**（锚定 rigid4：`zero_rows=3`, `zero_row_indices=[0,1,3]`, `zero_row_constraint_ids=['body']`）。有 `zero_rows` 时 `left_null_dim` 也会包含它们，但那不是自应力。
- `degenerate_rows` = **数值零行**的条数——该行涉及自由点（本应非零），但在**这个构型**上梯度为 0（重合端点上的 `distance`、基三角形共线 / D 在质心 / D 垂直底面的 `coplanar`、初始重合的 `rigid` 对……）。同样有 `degenerate_row_indices` / `degenerate_row_constraint_ids`（旧名 `degenerate_row_ids` = 约束 ids）。这是奇异构型，`rank`/`dof`/`self_stress_dim` 不可信。
- **`self_stress_dim = equations − zero_rows − degenerate_rows − rank(J)`**：非平凡自应力的维数（只支持在非零行上）。0.1.x 的 `equations − rank` 把锚定零行也算成了自应力，这是错的。锚定三角形（`fixed A,B` + `ab`）现在是 **0**，不再是 1；3-4-5 三角形再加 `angle=90°` 的 `self_stress_dim=1` 是真冗余。
- `rank_tolerance`：**始终是有效阈值**（不再返回 `null`）；`rank_tolerance_source` 是 `default` 或 `explicit`。默认 `max(m,n,1)·eps·σ₁`（**尺度相对、无绝对下限**；1e15 尺度下 angle 梯度 ~1e-15 不会被误判成 0，即不会被标 degenerate）。`singular_values` 给前 10 个奇异值（`singular_values_truncated` 表示是否截断），`rank_gap_ratio = σ_rank / σ_(rank+1)`（若存在）。
- `singular_configuration`：`degenerate_rows>0`、恰共线 `angle`、或 `rank_drop_suspected` 时为 true；`warnings` 里会解释。`rank_probe` 做两次确定性邻域扰动（step = 1e-4·max(1,|x|)）重算 rank：若邻域 rank 更高 → `rank_drop_suspected:true`（例：共面 rigid K4 → rank 5，邻域 6；共线 K4 → 3 vs 6；共线 1-1-2 → 2 vs 3）。**`singular_configuration:false` 不等于正则**：只表示没检测到这三类信号，不证明当前 rank 就是 generic rank；不要拿 `dof>0` 当机构证书。
- `verdict`：`unsatisfied`（`consistent=false`）/ `infinitesimally_rigid`（dof=0）/ `mechanism`（dof>0）。它只是线性代数标签；`dof` 是**一阶、当前构型、正则点**意义下的，不等于存在有限运动。
- `modes:true`：零空间的一组 SVD 基（L∞ 归一、符号归一、10 位小数），`max_modes` 控制条数。**只在 `consistent=true` 时返回**；不一致时 `modes:[]` + `modes_note` 说明省略原因（非解点处的零空间没有机构含义）。它不是唯一物理模态；自由刚体的平移/旋转会混在一起。
- `constraints[]`：每条约束的 `id/type/summary/unit/max_abs/norm/ok`（`ok` 用同一个 `tolerance`）。

## `solve`

- 多起点 `scipy.optimize.least_squares(method:"trf")`，**传解析 Jacobian（`jac=`）**；只在解析求值失败/非有限的退化试点上回退中心差分（为了从零长射线等死角里走出来）。
- `restarts` 默认 6，是**总起点数**（第 1 个是给定初值，其余是确定性扰动）；`max_nfev` 默认 2000；`tolerance` 默认 `1e-6`。
- 返回：`success`、**全精度** `points`、全精度 `x`（长度 = variables，按 `free_points` 名字数组的顺序）、`free_points`/`fixed_points`（名字数组）+ `*_point_count`、`starts_tried`、`nfev`、`njev`、`fd_fallbacks`、`jacobian`、`timed_out`、`attempt_errors`、`initial_residual`，以及解点处的整套 `analyze` 字段。
- `jacobian` 是事实标签：`"analytic"` = 本次所有 Jacobian 求值都是解析式（`njev>0` 且 `fd_fallbacks=0`）；`"mixed"` = 至少一次退化试点用了中心差分回退（`fd_fallbacks>0`，如零长射线的 angle）；`"not_used"` = 初始构型已满足约束、根本没跑 `least_squares`（`njev=0`）。不再一律写 `"analytic"`。
- **不再 round 到 6 位**：0.1.x 把 `points` 四舍五入到 6 位，但 `residual/consistent` 用全精度算，回填 `analyze` 可能得到相反结论（B4）。现在 `points` 就是解点坐标，回填后 `consistent` 与 `residual` 完全一致。
- `restarts < 6` 且没解出来时，`warnings` 会明确说“失败只是弱证据、请加 restart”。`success:false` 从来不是“不可行”的证明。
- `timed_out:true` 表示到时间预算；不是不可行。

## `core`

先多起点求解；若找到解 → `feasible:true`，`core:[]`。否则做**单遍 deletion filter**（逐条尝试删约束，若剩下的仍“不可行”就删），再（默认 `verify:true`）做一次更高预算的**最小性复核**。

**`core` 是候选冲突核（candidate conflict core），不是证明。** `core` 列表里的约束只是在当前数值预算下“一起解不出来”的一个候选；`minimal:true` 这种字段不再存在。发生了什么由这些字段说明：

| 字段 | 含义 |
|---|---|
| `feasible` | 是否找到了整模型的解（`true` 才带 witness）。可能是初始预算，也可能是 `verification` 的更高预算——看 `found_by` |
| `found_by` | `"initial_solve"` / `"verification"` / `null`（不可行） |
| `core` / `core_size` / `removed` | 候选核（`{id,type,summary,nrows}`）/ 其大小 / 被 filter 删掉的 id |
| `candidate_core` / `candidate_core_ids` | `true` iff `feasible=false`：`core` 只是候选；它的 id 列表在 `candidate_core_ids` |
| `filter_completed` | 删除筛选循环是否跑完（时间预算用尽/初次 solve `timed_out` 时可能 `false`） |
| `minimality_checked` | 高预算最小性复核是否完成（`verify:false` 或超时时 `false`） |
| `minimality_verified` | 复核结果：`true` = 候选核在同预算下仍解不出 **且** 每条单删都可满足；`false` = 被反证；`null` = 没查 |
| `warnings[]` | `restarts` 偏小、复核反证、超时等全部在这里 |
| `verification` | 复核的预算、逐条单删结果（可满足的 drop 带 `witness:{points,x}`）、`candidate_core_satisfiable`、`witness`、`minimality_refuted_by`、`full_from_witness`（成功时带 `points,x`）等 |
| `points` / `free_points` / `x` | `points` 是对应 `residual` 的坐标（可行时是 witness；不可行时是找到的最好配置）；`x` 按 `free_points` 顺序 |
| `residual` | 把 `points` 代回**整个模型**的残差（可自行复核） |
| `core_residual`（`best_residual` 为 0.1.x 旧名别名） | 同一 `points` 在**候选核**上的残差 |
| `starts_tried` / `nfev` / `njev` | 整个 core 调用（初次 solve + filter trials + 复核）的合计 |

**“最小”的正确含义**：冲突核 C 是 MUS 当且仅当 C 不可行，**且**每个 `C\{c}` 都可行。所以“删掉 C 里一条后能解出来”是**最小性成立**的迹象，不是反例。0.2.0 的复核按这个定义实际检查：

1. 用更高预算（`restarts ≥ 12`、`max_nfev ≥ 3000`）再解一次**候选核本身**。若解出来 → 给出 `verification.witness`（`kind:"candidate_core"`），并试图用它热启动整模型；整模型也解出来就返回 `feasible:true`。
2. 否则对候选核逐条**单删**并用同样预算再解：任一条单删仍“不可行” → 候选核不是最小的（`verification.minimality_refuted_by` = 那条 id，`minimality_verified:false` + warning）；全部单删都可行 → `minimality_verified:true`。

这全部是**数值证据**，不是证明。`verify:false` 可以关掉复核（更快，但 `minimality_checked:false`、`minimality_verified:null`），
此时 `core` 只保证是“删除筛选跑完后的候选”。`restarts` 小于默认 6 时结果会带 warning：小预算下“解不出”更可能只是局部极小。
`feasible:true` 若来自复核（`found_by:"verification"`），顶层 `restarts` 仍是用户给的小预算，但 warning 会说明 witness 来自 `verification.budget`（`restarts≥12`）。

**可行分支的 schema 与不可行分支一致**：都带 `caveat`、`points`、`free_points`、`x`、`residual`、`core_residual`、`best_residual`、`warnings`、`verification`（可行分支为 `null`）、`found_by`。0.1.x 的可行分支没有 caveat、只有裸 `solution_x` 向量，已修。

## 例子（0.2.0 实测）

- **自由四面体** `{rigid:[A,B,C,D]}`：variables=12, equations=6, rank=6, **dof=6**, `left_null_dim=0`, `zero_rows=0`, `self_stress_dim=0`。
- **锚定四面体** 固定 A,B,C：variables=3, rank=3, **dof=0**, `zero_rows=3`, `left_null_dim=3`, **`self_stress_dim=0`**（0.1.x 报 3，是三条固定-固定零行）。
- **锚定三角形**：fixed A,B；AB=1, AC=1, BC=√2。variables=3, equations=3, rank=2, **dof=1**, `zero_rows=1`（`ab`）, `left_null_dim=1`, **`self_stress_dim=0`**；`mode 1` 的 C 位移 `[0,0,1]`。去掉 `ab` 后 equations=2、`zero_rows=0`、`self_stress_dim=0`。
- **真冗余角度**：3-4-5 三角形再加 `angle(B,A,C)=90°`：consistent，rank=3，dof=6，`zero_rows=0`，`self_stress_dim=1`（这一条是真冗余）。
- **`coplanar` 离面仰角**：单位四面体 D=(0,0,1) → `residual=1.130286 rad`、`consistent=false`、rank=1、dof=11（正则点）；D=(900,0,90)（离面 5.71°）→ `0.099705 rad` / false / rank1；D=(900,0,0) → 0 / true；无关远点 E=1e4/1e6 或整体缩 1e-4 结果不变。
- **冲突核**：`distance(A,B)=2, distance(B,C)=2, distance(A,C)=5, distance(C,D)=1` → `feasible=false`，`core=[c1,c2,c3]`，`removed=[c4]`，`candidate_core:true`，`filter_completed:true`，`minimality_checked:true`，`minimality_verified:true`（三条单删各自可满足），`verification.candidate_core_satisfiable:false`。
- **一条不可能固定边**：A、B 都固定，distance=2 但实际差 1 → core 仅 `[bad]`。
- **`restarts=1` 的假不可行**（0.1.0 B6 反例，angle 模型）：0.1.0 `core(restarts=1)` 报 `feasible:false, core=全部 6 条, minimal:true`；0.2.0 的复核用 `restarts ≥ 12` 找到整模型 witness（`verification.full_from_witness.success:true`），返回 `feasible:true` 并带 warning。

上面的 JSON 在 [`examples/`](./examples)。

## 边界与 caveat

- **一阶、局部**：`dof>0` 只是当前构型（正则点）的无穷小机构，不保证能积分成有限运动；`dof=0` 只是无穷小刚性，不保证全局刚性/唯一实现（镜像解、另一分支）。没有二阶刚性、预应力稳定性、有限运动、全局判定、pebble game。
- **`rank` 是阈值产物**：默认 `max(m,n,1)·eps·σ₁`（尺度相对、无绝对下限）；显式 `rank_tolerance` 会按原样使用。奇异构型（`singular_configuration:true`）上 `rank/dof/self_stress` 只是数值约定，`warnings` 会提示。
- **`singular_configuration:false` 不是正则性证书**：它只表示没检测到零梯度行、恰共线 angle、或 `rank_probe` 的邻域升秩。`rank`/`dof` 仍只是当前点的一阶线性化；`rank_probe` 只有两次确定性扰动，可能漏检（也可能对显式 `rank_tolerance` 敏感）。
- **恰共线的 `angle`**：残差不可微，梯度是选定的非零次梯度（只为不把该行当 0 行）；`singular_configuration:true`。
- **`self_stress_dim`** 按 `equations − zero_rows − degenerate_rows − rank` 定义（非平凡自应力，排除结构零行和数值零行）。它随构型变化；`rigid` 用全连接距离编码时 k≥5 有真冗余，这不是 bug。
- **`tolerance` 是混合单位的绝对阈值**（见上），不是统一几何误差；`consistent` 只是“所有原始残差 ≤ tolerance”。
- **`solve` 是局部非凸最小二乘**：`success:false` 只等于“这些起点没找到”；`restarts` 是总起点数；`core` 的删除筛选结果随约束顺序/预算变化，且同一模型可能有多个冲突核（只给找到的那个候选）。
- **`core` 不是证明**：`minimality_verified:true` 也只是高预算复核下的数值证据；它可能被更强的求解预算/初值推翻。`core` 的“不可行”= 多起点最小二乘没找到解。没有证书、区间/符号证明、不可满足性证明。
- **`rigid`** 的语义是“把这组点初始的两两距离全部冻结”，不是有朝向的 SE(3) 姿态变量，也不是关节/链；`k≥5` 冗余；初始重合/共线的点对会产生退化零行（`degenerate_rows`，会被警告）。
- **没有**不等式、接触/摩擦、动力学、弹性、材料刚度、Hessian/切线刚度、预应力稳定化、关节（revolute/prismatic/...）、惯性/质量、装配语义。不是 FEM / 运动学软件。
- **数值范围**：`MAX_POINTS=80`、`MAX_CONSTRAINTS=240`、`MAX_ROWS=1200`；坐标、`distance` value、`plane` origin/normal、`position` target 的绝对值必须 ≤ `1e100`，否则 `NUMERIC_OVERFLOW`。残差/Jacobian 出现非有限值、或 worker 响应出现非有限数时也返回干净的 `NUMERIC_OVERFLOW`（worker 不再 JSON 崩溃成 `BACKEND_FAILED`）。`tolerance`/`rank_tolerance` 非有限或 ≤0 → `INVALID_ARGUMENT`。
- **`_safe_residual` 的退化罚**：求积时遇到零长射线等退化求值，残差会临时置为常数 `1e3` 的平台（`NUMERIC_OVERFLOW` 除外，会直接报错）。这只影响求解器路径，`analyze` 不会看到平台。
- 没有 system prompt、没有门禁、没有强制调用；模型要自己把骨架写对。

## 验证

`npm test`：**27/27**（`node --test test/rigid.test.mjs`；另由测试调用 `test/numeric_checks.py` 做 23 项 FD/公式检查）。

覆盖：schema/渲染；锚定三角形 rank2/dof1/`zero_rows=1`（含 `zero_row_indices`/`zero_row_constraint_ids`）/`self_stress_dim=0` 与 mode；远处初值 solve（解析 Jacobian：`njev>0`）与全精度回填；`solve.x`/`free_points` 名字数组/schema；`jacobian` 的 analytic/mixed/not_used 三态；`rank_probe`（共面/共线 rigid K4、共面 1-1-2）；默认 `rank_tolerance` 尺度相对（1e15 的 angle 不误标退化）；自由四面体 dof6/锚定 dof0；3-4-5+90° 真 self-stress；`angle` 弧度残差、共线非零次梯度+奇异警告；`coplanar` 离面仰角（远离面 D=(900,0,90)/1e6、无关远点 E=1e4/1e6、微缩 1e-4、缩放不变、退化 base/质心）；`distance=0` 拒绝 + `coincident` 3 行；`zero_rows`/`left_null_dim`/`self_stress_dim` 记账；退化构型告警；`rank_tolerance` 有效值与显式值；不一致时 modes 省略；2-2-5 候选核 + 最小性复核；core 可行分支统一 schema；`restarts=1` 假不可行被复核翻案；小 `restarts` 警告；`NUMERIC_OVERFLOW`；非法模型；全约束类型 FD 解析 Jacobian（含近共线、coplanar 离面角）；help。

0.1.0 → 0.2.0 的修复清单（对应早期原型的 B1–B8）：

- B1 coplanar 全局 bbox³ 归一 → **四点离面仰角（弧度）**；无关远点/微缩/“远点自己是第 4 点”都不再洗白 `consistent`/rank。
- B2 `distance=0` → 拒绝（`INVALID_MODEL`，提示用 `coincident`）；新增 `coincident`（3 行）；退化零行 → `degenerate_rows` + warning。
- B3 `cosθ−cosθ0` → 弧度角度差 `atan2(‖u×v‖,u·v)−θ0`；解析梯度含共线次梯度、近共线 FD 复核；单位在 `unit`/help/README 写明。
- B4 solve 输出 6 位 round → 全精度 `points`；`analyze` 回填 round-trip 一致。
- B5 `self_stress_dim = m−rank` → `left_null_dim` + `zero_rows` + `degenerate_rows` + 非平凡 `self_stress_dim`。
- B6 `minimal:true` → `candidate_core` / `filter_completed` / `minimality_checked` / `minimality_verified` + 高预算复核 + 小 `restarts` 警告；`timed_out` 不再被当作不可行。
- B7 feasible 分支 schema 统一（`caveat`、`points`、`free_points`、`x`、`residual`…）。
- B8 极大有限数 → `NUMERIC_OVERFLOW`（坐标上限 + 残差/Jacobian 有限性检查 + worker JSON 兜底）。
- 另外：`least_squares` 传解析 `jac`（退化安全 FD 回退）；`rank_tolerance`/`singular_values`/`rank_gap_ratio` 输出；`modes` 不一致时省略；`modes` 精度 6→10 位小数。

独立复核后的二轮修复（仍 0.2.0）：

- **B1 残留**：det/中位距离³ 在“D 自己离面很远”时仍被摊小（D=(900,0,90) → 9.7e-7 → true）→ 改成上面的**质心离面仰角 θ（弧度）**；`D=(900,0,90)` 现在 0.0997 rad / false / rank1。补回归与 FD。
- **solve schema**：`**analysis` 的 `free_points: int` 盖掉了 `solve.free_points` 的名字数组，且 `solve` 没有 `x` → analysis 拆出 `free_point_count`/`fixed_point_count`，`free_points`/`fixed_points` 改为名字数组；`solve.x` 全精度、按 `free_points` 顺序；补测试。
- `jacobian` 不再恒为 `"analytic"` → 事实标签 `analytic` / `mixed` / `not_used` + `fd_fallbacks` 计数。
- `zero_row_ids` 语义：新增 `zero_row_indices`（行号）与 `zero_row_constraint_ids`（约束 id），旧名保留为后者的别名并写明；`degenerate_*` 同理。
- `singular_configuration:false` 不再被当成“正则”：新增 `rank_probe` / `rank_drop_suspected`（邻域扰动升秩探测，例如共面 rigid K4 rank5→6、共线 K4 3→6、共线 1-1-2 2→3）；README/help 明确写 “false 只表示没检测到，不是证书”。
- 默认 `rank_tolerance` 去掉 `max(σ₁,1)` 的绝对下限 → `max(m,n,1)·eps·σ₁`：1e15 尺度的正常 angle 不再被误标为退化/奇异（避免“按行判 degen”与 SVD rank 阈值不一致）。
- `core`：`found_by`（initial_solve / verification）；`verification.drops` 的可满足 drop 带 `witness:{points,x}`；`full_from_witness` 成功时带 `points,x`；复核找到 witness 时保留小 `restarts` 警告。

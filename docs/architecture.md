# 多 SoC 架构与扩展指南

更新日期：2026-12-30。当前实机验证平台是 RK3566 与 RK3588（Orange Pi 5 Plus，rknpu 0.9.8）；RK3568 共用 RK356x 后端但尚未单独上板验证。RK3588 已实现并在实机验证：C2=8 host 布局、FP16 MatMul（含 native-A 非 32 倍数补齐）、逐元素 Add/Sub/Mul/Div/Max 与 per-channel 广播、Concat/Split、dense/depthwise/C3 卷积、MaxPool、Upsample、LUT Sigmoid/SiLU/Exp、Softmax、layout 变换、MatMul B 打包及三核并行调度。库通过 `Architecture::conv2d_channel_plan` 与 `Device` 尺寸查询隐藏 SoC 差异，yolo.cpp 的 RKNPU 后端不再包含 SoC 分支。

这份文档说明库内哪些部分与 SoC 无关、哪些部分必须按 SoC 隔离，以及增加新芯片、多 NPU 调度、算子和驱动后端时的落点。

## 1. 设计原则

- 公共 API 不暴露具体寄存器或数据平面布局。调用方看到 `Device`、`Buffer`、`Tensor`、`Program`、`Soc` 和能力信息。
- 所有 SoC 差异放在 `src/arch/<soc>/`。通用代码不写 `rk3566`/`rk3588` 条件分支，也不假设 CBUF bank 数、C2 平面数或 PC 取指计数比例。
- 硬件小布局（C2、N0/K0、寄存器位域、精度字段、DPU 模式）属于架构编码器；容量、核心数、CBUF 和 PC chain 参数属于 profile。
- 不支持或尚未验证的能力必须在提交前明确报 `Unsupported`，不静默使用另一种布局，也不回退 CPU。
- 只有抓取、板端对照或自研命令复跑过的编码才标记为已验证。公开资料给出的 RK3588 参数只能作为实现起点，不能作为验证结果。

## 2. 分层

| 层 | 主要文件 | 职责 |
|---|---|---|
| 公共 API | `include/rknpu/` | `Device`/`Buffer`/`Tensor`/`Program`、Feature tensor 与高层算子、`Soc`、`DeviceInfo`、`OpenOptions`、错误和类型 |
| 设备与提交 | `src/device.cpp`、`src/program.cpp`、`src/uapi.hpp` | DRM 节点、BO 分配/映射、命令/任务缓冲、提交、失败上下文处理；当前实现厂商 `rknpu` UAPI |
| SoC 识别 | `src/soc.cpp`、`include/rknpu/capability.hpp` | 从设备树读取 compatible，提供显式覆盖入口 |
| 架构接口 | `src/arch/machine.hpp`、`src/arch/registry.cpp` | `MachineProfile`、`PcChainSpec`、`Conv2dJob`/`MatMulJob`、`Architecture` 抽象和工厂 |
| SoC 后端 | `src/arch/rk356x/`、`src/arch/rk3588/` | 寄存器/布局相关的算子编码、布局尺寸查询和卷积通道分块计划；RK356x/RK3588 均已实现主要算子并在实机验证 |
| 公开算子 API | `src/program_ops.cpp`、`src/ops/` | 校验 Feature/Contiguous tensor 并把公开 `Program` 参数包装为 job，按架构分发；内部入口保留供测试/调试。独立 Sigmoid 通过 `ActivationJob` 分发到 RK356x 的 LUT 编码器 |

RK356x 的卷积编码器现在会为一个逻辑算子生成多条按输入行切分的 band 任务链；Program 仍只负责通用的任务/PC-chain 组装。空间 tiling、权重流式加载、`WEIGHT_REUSE` 和 LUT/转换任务的排列都属于架构后端。
| 测试/工具 | `tests/`、`tools/` | CPU 参考测试、能力/profile 测试、重放工具 |

`Program` 里只放与 SoC 无关的任务描述符和命令缓冲组装。PC tail 的目标、寄存器、`amount_scale` 和命令块对齐来自 `PcChainSpec`。具体算子要写哪些寄存器、用什么布局、CBUF 如何分 bank，都来自 `Architecture` 的实现。

## 3. SoC 识别和能力

`include/rknpu/capability.hpp` 定义：

```cpp
enum class Soc { Unknown, Rk3566, Rk3568, Rk3588 };
```

`Device::open()` 读取 `/proc/device-tree/compatible`（或 `/sys/firmware/devicetree/base/compatible`），匹配 `rockchip,rk3566`、`rockchip,rk3568`、`rockchip,rk3588`。也可以显式覆盖：

```cpp
rknpu::OpenOptions options;
options.node = "/dev/dri/card1";
options.soc = rknpu::Soc::Rk3588;   // 仅用于测试/特殊启动环境；正常应留 Unknown 自动检测
auto device = rknpu::Device::open(options);
```

`DeviceInfo` 现在包含：

- `soc`：识别到的 SoC；无法识别时为 `Soc::Unknown`。
- `npu_cores`：该 SoC 的 NPU 核心数（RK3566/RK3568 为 1，RK3588 为 3）。
- 原有 DRM/驱动版本、IOMMU 和节点信息。

无法识别的 SoC 仍可以打开设备做内存/基础测试，但任何算子编码都会报 `Unsupported`。这避免把某个未验证 SoC 误当成 RK356x。

## 4. 架构后端

`Architecture` 接口在 `src/arch/machine.hpp`：

```cpp
class Architecture {
public:
    virtual const MachineProfile& profile() const noexcept = 0;
    virtual const PcChainSpec& pc_chain() const noexcept = 0;
    virtual void encode_conv2d(Program&, const Conv2dJob&) = 0;
    virtual void encode_matmul(Program&, const MatMulJob&) = 0;
};
```

`Conv2dJob` 同时承载稠密和 depthwise 卷积参数；`MatMulJob` 承载 M/K/N。通用算子函数在 `src/ops/` 构造 job，再通过 `Program` 所属 `DeviceState::architecture` 分发。每个 SoC 自己验证几何、dtype、缓冲大小和硬件限制。

### 当前 profile

| profile | 核心数 | CBUF | PC `amount_scale` | 编码器状态 |
|---|---:|---:|---:|---|
| RK3566/RK3568 | 1 | 8 bank × 32 KB | 1 | 已实现并只在 RK3566 上验证 |
| RK3588 | 3 | 12 bank × 32 KB | 2 | C2=8 host 布局、全部已实现算子（实机验证）、三核并行调度、host-weight 卷积自动分块与尺寸查询 |
| Unknown | 0 | 0 | 1（默认） | 报 `Unsupported` |

RK3588 的 `amount_scale=2`、12 个 CBUF bank 和 3 个核心来自公开资料/目标平台约束；实机 FP16 MatMul 与多核提交已通过，覆盖了 `amount_scale=2` 的 PC 链参数和 3 核 profile。`tests/test_architecture.cpp` 锁定了这些 profile 数值。

### RK3588 的已知差异（来自公开资料与实机验证）

这些差异不应泄漏到通用代码，应只出现在 `src/arch/rk3588/`：

- RK3566 FP16 的 feature C2 为 4，权重分组为 N0=8、K0=16，输出 C2=4；RK3588 的公开资料中 feature C2 通常为 8，权重分组为 N0=16、K0=32。
- CNA/CMAC/ACCU 的精度字段位置与 RK3566 不同；RK3588 的 `CORE` 合并了部分 RK3566 分开的 CMAC/ACCU 控制，任务 `op_enable` 位图也不同。
- RK3588 的 DPU/DPU_RDMA 要求与 RK3566 的纯 CNA/DPU 路径不完全相同；部分公开实现为了普通卷积也会启用 DPU_RDMA。
- PC `PC_REGISTER_AMOUNTS` 使用 128 位对计数（`amount_scale=2`）。这已放在 `PcChainSpec` 中，由 `Program` 通用计算，不写死在编码器里。
- 3 个核心的提交/任务分配尚未实现，见下一节。

当前 RK3588 后端的 host 布局、MatMul、EW、Concat/Split、卷积/池化/上采样/激活、Softmax、layout 变换、MatMul B 打包与三核并行调度均已落地并完成板端验证；yolo.cpp 已端到端验证 YOLOv8/YOLO11/YOLO26 共 9 个模型。具体范围和实机步骤见 [rk3588-port.md](rk3588-port.md)。

## 5. Program、PC chain 与当前单链限制

`ProgramState` 目前保存一条按顺序排列的任务链。提交时：

1. 每个任务生成 `body + 4` 个 PC tail word。
2. 任务之间用 `PcChainSpec` 提供的目标/寄存器地址连接；`PC_REGISTER_AMOUNTS` 按 `amount_scale` 计算。
3. 命令块按 `chunk_alignment` 对齐，任务描述符记录 `regcmd_addr`。
4. 提交前对命令缓冲、任务描述符和本程序引用的所有缓冲执行 `MEM_SYNC(0x1)`，把 CPU 侧修改 clean 到设备视图；提交后对引用缓冲执行 `MEM_SYNC(0x2)`，使 CPU 读回看到 NPU 写入。命令和任务描述符按切片缓存：同一 `Program` 的 generation 未变时（`reuse_cache`）直接复用已提交过的缓存缓冲，不再重写描述符或对它做一次 mem-sync，只更新本次必需的状态。按序任务切分出的 `JobSlice`、各核区间、`core_mask`、链尾标记和每片布局（`chunk_offsets`/字节数）也按 generation 缓存，generation 未变时不再重扫任务和并行组，也不再为每个切片分配临时向量。
5. `submit.core_mask` 对串行任务使用 profile 的 `default_core_mask`（RK3588 为 `1`）；并行任务组按可用核数使用 `0x3` 或 `0x7`，并按驱动的 `subcore_task[]` 布局（1/2 核用槽位 0..1，3 核用槽位 2..4）填写每个核的任务区间。
6. Job 级提交 flags 由 `ProgramState::job_flags` 决定（默认 PC+ping-pong `0x5`）；RK356x 的 SiLU 融合图需要 PC-only `0x1`，由架构编码器在追加 LUT loader 任务时设置。
7. 若最后一个任务带有后端标记的 `reset_after_submit`（当前是 RK356x PPU 池化任务），提交成功后会通过驱动的 action flags `6` 执行一次复位。原因是以 PPU 结尾的 job 完成后，下一个非 PPU job 会挂起；同一 job 内 PPU 后接 DPU/卷积任务则不需要该复位。该清理只作用于最后一个任务，属于后端行为，不放进通用算子编码逻辑。

这保证了 RK3566、RK3588 的串行路径可以共用同一套 Program 组装代码。RK3588 上带并行组标记的独立任务（当前包括单个 MatMul 的 M tile、concat 的输入段、split 的输出段）会被展开到多个核心；无标记的任务和跨组依赖仍按串行提交屏障执行。

## 6. 多 NPU 的设计扩展点

RK3588 有 3 个 NPU。多核能力分两层考虑：

### 6.1 当前已做

- `DeviceInfo::npu_cores` 和 `MachineProfile::cores` 暴露真实核心数。
- `MachineProfile::default_core_mask` 与 `PcChainSpec` 让通用提交逻辑不硬编码“永远只有一个核心”或“永远使用 core 0”。
- RK3588 的 MatMul（含 1/2/3 核并行及非 32 倍数补齐）、EW、concat/split、Conv/depthwise/C3、MaxPool/Upsample、Softmax、layout 变换和 B 打包有独立的硬件测试；RK356x 算子测试仍按 SoC gate 跳过 RK3588。`test_architecture` 还覆盖两端架构的通道分块计划与尺寸查询。未实现或未通过实机验证的能力不会被测试误报为通过。
- `Program::submit` 支持“并行组”：同一组内任务互不依赖且写不重叠，可轮询分到多个核心；组与组/串行任务之间有同步提交屏障。`Program::set_core_limit(n)` 可限制并行核数（1 禁用多核）。

### 6.2 计划的多链执行模型

要把一个算子或独立工作分配到 3 个核心，需要把当前“一条 PC 链”扩展成多链计划：

```text
TaskPlan
  ├── TaskChain 0  (core affinity, independent tasks)
  ├── TaskChain 1  (core affinity, independent tasks)
  └── TaskChain 2  (core affinity, independent tasks)
```

原则：

- 每条 chain 内部仍是顺序 PC chain；chain 之间没有隐式依赖，不能互相等对方的部分结果。需要跨核归约的算子（例如某些 MatMul/Softmax）必须先显式拆成多阶段并插入同步点，不能直接把一条依赖链拆开。
- 卷积的常见切分是输出通道或输出空间分块；各 chain 写互不重叠的输出区域。编码器/tiler 负责产生这些 chain，Program 和公共 API 不需要知道寄存器布局。
- 调度层根据 `npu_cores` 和核心占用把 chain 分配给核心。厂商 `rknpu` 的一个 job 可以用 `core_mask` 加 `subcore_task[]` 描述多个任务区间；其他驱动可能使用每个核心独立的上下文/job。这两种差异应放在驱动/提交层，不应进入算子编码器。
- 公共 `Program` API 保持“追加算子、一次 submit”的语义；submit 等待所有 chain 完成，任一 chain 失败就把当前设备上下文标记为不可用，与现有错误策略一致。
- 多核调度应是一个独立层，而不是在 `Device` 或每个编码器里散落 `if (cores > 1)`。

当前已实现最小闭环：并行组 + 同步屏障 + 按核拆分 PC 链 + `subcore_task[]` 路由，MatMul M tile、concat 输入段与 split 输出段都是并行组，1/2/3 核已在 RK3588 实机验证。多链（TaskChain）显式计划和跨核同时运行不同算子仍未实现。

## 7. 驱动/UAPI 边界

当前 `src/device.cpp` 和 `src/program.cpp` 直接实现厂商 `rknpu` 的 DRM UAPI：内存创建/映射、action、40 字节任务描述符、PC-chain submit 等。RK3566 与 RK3588 均已实机验证；RK3588 复用这条设备层路径，并增加了显式 `subcore_task[]` 路由（三核用槽位 2..4）、C2=8 layout 和三核并行提交。

主线的 `rocket` 驱动是另一套 UAPI，不能假定与当前 `rknpu` 结构相同。若需要支持它，应新增一个驱动后端接口（打开/分配/映射/提交/任务描述符），让 `Device` 依赖抽象的驱动后端；SoC 编码器继续保持与 UAPI 分离。当前 `PcChainSpec` 是硬件 PC 块取指比例相关的参数，放在架构层；如果未来发现它也随驱动变化，应随提交格式一起移到驱动后端。

## 8. 增加一个新 SoC

1. 在 `include/rknpu/capability.hpp` 增加 `Soc` 枚举和字符串。
2. 在 `src/soc.cpp` 增加设备树 compatible 匹配；未识别的 SoC 继续返回 `Unknown`。
3. 在 `src/arch/<soc>/` 增加 profile/`Architecture` 实现和工厂，在 `src/arch/registry.cpp` 注册。
4. 在该目录实现需要的 job 编码器。寄存器值、布局、精度字段和约束全部放在这个目录；通用层只能通过 `ProgramAccess`/`BufferAccess`/`PcChainSpec` 交互。
5. 在 `tests/test_architecture.cpp` 增加 profile 断言；为具体算子测试增加 SoC gate，避免未实现的核心被误跑。
6. 在真实板卡上抓取/重放或对照 CPU 参考，更新 `docs/register-atlas.md`。没有实机证据的参数保持 `Unsupported`。
7. 如果 UAPI 不同，按第 7 节增加驱动后端，不要把 UAPI 差异写进算子编码器。
8. 如果新 SoC 的 host 侧平面布局/权重排列不同，在 `Architecture` 中实现 `pack_*` host codec；未实现的架构保持 `Unsupported`，不要在通用 `Device` 或测试里硬编码 RK356x 的 C2=4 布局。

## 9. 增加一个新算子

1. 在 `src/arch/machine.hpp` 增加一个明确的 job 结构（含输入/输出 Buffer 指针和逻辑属性）。
2. 在 `Architecture` 增加一个虚方法；每个已支持 SoC 的后端决定是生成命令还是报 `Unsupported`。
3. 在 `src/ops/` 做通用参数校验/分发。若属于未来公开 API，其签名必须保持与 SoC 无关。
4. 为后端写 CPU 参考的硬件测试；只在对应 SoC 已验证时运行。若算子需要额外任务或固定的 LUT/常量表（例如 SiLU），把这些内容保留在 `src/arch/<soc>/`，不要放进通用层。
5. 更新 `docs/register-atlas.md` 和覆盖矩阵。
6. 若硬件单元在任务完成或提交收尾时有特殊状态要求，由编码器在任务上留下显式标记（例如 RK356x PPU 的 `reset_after_submit`），不要把这个判断散落进每个调用点。

不建议通过 `#ifdef SOC` 把多个 SoC 的寄存器分支塞进同一个函数。共用逻辑应抽成与布局无关的几何/对齐辅助代码；寄存器序列放在各自 `src/arch/<soc>/`。

## 10. 内存与布局约定

- `Device::allocate` 在建立映射后清零整个 BO，并立即用 `MEM_SYNC(0x3)` clean+invalidate。驱动可能复用未清零页面，而硬件会读取行/原子填充区域；未初始化尾部曾导致任务超时。调用方可以在清零后的缓冲上只写有效数据，但不能依赖未初始化区域的旧值。
- BO 分配使用 `MachineProfile::mem_alloc_flags` / `mem_core_mask`；RK3566 为 `0x403` / `1`（任务缓冲再加 kernel mapping `0x8`）。这是驱动 UAPI 的缓存/映射属性，放在 profile 而不是算子编码器。
- `Program::submit` 负责 CPU/NPU cache 一致性：提交前对命令、任务描述符和引用缓冲做 clean（`0x1`），提交后对引用缓冲做 invalidate（`0x2`）。`RknpuMemSync.size` 必须使用请求时的 `user_size`，不能用页对齐后的分配大小，否则驱动报 `EINVAL`。
- 公开高层 API 的特征张量固定为架构 aligned C2 存储，`Program` 只接受这种特征张量；Contiguous tensor 保留用于权重打包/内部 FP16 MatMul 与原始数据；公开 `Program` 不暴露 FP32 MatMul 输出。低层 `Program::conv2d` 仍接受调用方打包好的权重 Buffer；高层 `Program::conv2d(input, weight_nchw, bias, output, attrs)` 则由库按 `Architecture` 打包权重，并在需要时按 SoC 计划完成输入通道分块、逐块卷积、部分和累加和最终 SiLU。`Device::compact_c3_storage_bytes` / `matmul_b_storage_bytes` 提供布局尺寸查询，调用方不写 SoC 相关公式。因为高层特征张量只有一种 canonical 布局，算子之间不需要插入 Compact↔Aligned 的设备侧转换；host 边界由 `Device::write_feature/read_feature` 转换。
- 特征布局支持 `FeatureLayout::Compact`（平面 `H*W`）和 `Aligned`（`align4(H*W)`）；RK3566 的 Conv（dense/depthwise）与 Concat/Split 已支持 aligned 输入，其他特征算子使用 aligned。独立 Sigmoid 只接受 aligned Feature tensor，内部使用 DPU-only LUT + FP32→FP16 转换任务，不经过 CPU/PPU。需要空间 band tiling 且平面不是 4 的倍数的形状同样支持：H=W=65、C=32、N=8 已在 compact 和 aligned 输入下通过。此前报告的该形状误差来自测试参考未使用 FP16 舍入后的输入/权重，修正参考后已消除；编码器没有针对平面 4 倍数的限制。
- 调用方拥有张量内存和生命周期；`Program` 保留对本程序使用缓冲的引用。提交失败后的 `Program`/`Device` 上下文策略保持现有约定：要求重新打开 Device。

## 11. 验证状态

| SoC | 设备打开/SoC 识别 | profile | FP16 MatMul | FP16 Conv | Depthwise | MaxPool (PPU) | Upsample 2x | Concat/Split | EW (Add/Sub/Mul/Div/Max) | RK3588 多核 |
|---|---|---|---|---|---|---|---|---|---|---|
| RK3566 | 已验证 | 已验证 | 已验证（M 2..2047） | 已验证（含 bias） | 已验证（含 bias） | 已验证（K3/K5，宽度分带） | 已验证（C2=4 组任务） | 已验证（通道轴拷贝） | 已验证（同形状 Add/Sub/Mul/Div/Max） | 不适用 |
| RK3568 | 逻辑上共用 RK356x | 已验证（静态） | 共用后端，未单独上板 | 共用后端，未单独上板 | 共用后端，未单独上板 | 共用后端，未单独上板 | 共用后端，未单独上板 | 共用后端，未单独上板 | 共用后端，未单独上板 | 不适用 |
| RK3588 | 已验证 | 已验证 | 已验证（M tiling、normal/native A、1/2/3 核） | 未实现 | 未实现 | 未实现（Unsupported） | 未实现（Unsupported） | 已验证（DPU 纯拷贝，通道段并行） | Add/Sub/Mul/Max 已验证；Div 未实现 | 已实现（MatMul M tile、concat/split 段并行组，实机验证） |

具体算子硬件测试在没有可用设备或检测到尚未支持编码器的 SoC 时会 skip；`architecture` 测试不依赖硬件，用于防止 profile 数值被无意改掉。

公开 FP16 MatMul 的当前支持范围是 `M=2..2047`、`K` 为 16 的倍数且不超过 8192、`N` 为 8 的倍数且不超过 8192，A 支持 normal `[M,K]` 或 A-native `[K/4][align4(M)][4]`，结果为 FP16 Feature `[C=N,H=M,W=1]`（保存 `(A*B)^T`）；单任务 A 输入读上限约 32KiB，编码器自动按 M 分块并拼接输出；`M=1` 报 `Unsupported`。库不提供通用 FP32 算子/输出或 FP32 测试。FP16 Softmax 在 RK3566 厂商 runtime 中由 CPU 执行，本地寄存器地图没有独立 softmax/exp/reduction 单元；本库通过自定义多阶段纯 NPU 路径实现了 `[C][H][1]` 布局的 Softmax（最大/和归约、LUT Exp、广播、归一化）。Feature↔normal 转换、逻辑 Feature 转置（`transpose_feature`）和单 head QK→Softmax→PV 已通过板端验证；剩余多 head 拆分/合并、reshape、pe/proj 和完整 YOLO attention 接入。

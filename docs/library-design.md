# 通用 RKNPU 算子库设计

本设计对应 2026-12-17 批准的独立库方案。库不包含 `yolo.cpp` 的后端或模型加载器，完整网络的算子排序由调用方负责。

> 实现进度（2026-12-25）：设备、`Buffer`/`Tensor`、`Program` 已实现；公开 FP16 MatMul（`matmul_normal_a`/`matmul_native_a`；M=2..2047、A normal/native、C-feature FP16 输出；attention 尺寸 400x32x400 已验证）、稠密 Conv2D、depthwise Conv2D（含可选 FP32 bias、可选融合 SiLU，以及空间 band tiling 和权重流式加载）、FP16 MaxPool（PPU，含大宽度水平分带）、FP16 最近邻 2x Upsample（DPU unpooling，含与卷积的链式布局）、FP16 Concat/Split（DPU 通道拷贝，含与卷积的链式布局）和 FP16 同形状 Add/Sub/Mul/Div/Max（DPU EW）的内部编码器已通过 RK3566 实机测试。FP16 Softmax 已在 `[C][H][1]` 布局上以纯 NPU 多阶段路径实现（MaxPool 行 max + 广播/Exp LUT/平方 + depthwise 行 sum + Div，C%16、H≤1022）并通过板端测试；Sigmoid 的 NPU LUT 路径、Sub/Div/Max、per-channel 广播和 Exp LUT 也已实现，Feature↔normal 布局转换（`Program::feature_to_normal`/`normal_to_feature`）、逻辑 Feature 转置（`Program::transpose_feature`）和完整单 head QK→Softmax→PV 链路已通过板端测试（T=64/400、dim=32、hd=64）；轻量 Feature reshape（`Device::reshape_feature`）、标量 `Program::scale` 和按 YOLO11n 尺寸的多头 C2PSA attention 模块（qkv Conv→split/reshape→QK/scale/Softmax/转置/PV→concat→pe/Add/proj）也已通过板端测试；PSABlock residual/FFN、C2PSA wrapper、SPPF 完整块（大 C MaxPool+concat+conv）及大 C MaxPool/Upsample 形状均已通过板端回归（ctest 23/23）；剩余仅为 yolo.cpp 项目后端接线与端到端模型验证（按约定由用户完成）。MaxPool 作为独立 Program 时的收尾复位也已实现并通过回归测试。多 SoC 的后端/profile 分层和设备树识别已落地；RK3588 已实现 C2=8 host 布局、FP16 MatMul、逐元素 Add/Sub/Mul/Max、Concat/Split 和三核并行调度并在实机验证，其余算子（Conv/depthwise/C3、MaxPool、Upsample、LUT 激活、Softmax、Div、layout 变换、B 打包）和 conv 权重打包尚未实现。公开 host 侧布局转换和权重打包 API 已实现（由 Device 按 SoC 后端分派；RK3588 仅 feature 布局和 MatMul 权重）；Conv/Concat/Split 已支持 aligned 特征输入；BO 缓存同步已修复提交超时问题；公开 `Program` 高层算子方法（conv2d、max_pool2d、upsample2x、concat、split、binary、sigmoid、silu、relu、softmax、scale、feature_to_normal、normal_to_feature、transpose_feature、matmul_normal_a、matmul_native_a）和 feature tensor host I/O、零拷贝 `Device::reshape_feature` 已实现并通过端到端测试。当前特征张量统一使用架构对齐 C2 布局，高层 API 不暴露 Compact/转换细节；调用方仍需负责权重/bias 缓冲、输出张量分配和 Program 构建。分层和扩展点详见 `docs/architecture.md`、`docs/rk3588-port.md`。

> 更新（2026-12-30）：RK3566/RK3588 的主要算子与 host 布局/打包 API 均已实现；新增 host-weight `Program::conv2d(..., weight_nchw, bias, ...)`（库内按 `Architecture::conv2d_channel_plan` 完成 SoC 通道分块/累加/最终 SiLU）和 `Device::compact_c3_storage_bytes`/`matmul_b_storage_bytes` 尺寸查询。yolo.cpp 的 RKNPU 后端已接入并通过 9 个模型的 RK3588 实机验证，后端仅保留图 lowering 与库调用，不含 SoC 分支。

## 边界

- 目录：`include/rknpu`、`src`、`tests`、`tools`。
- 构建产物只依赖 Linux DRM 接口，不链接厂商 runtime、RKNN-Toolkit、Mesa 或 TFLite。
- 第一版计算 dtype 为 FP16；**不提供通用 FP32 算子、FP32 张量输出或 FP32 测试**。FP32 仅保留在硬件必需的累加、Conv 静态 bias、LUT 内部中间缓冲，以及 host I/O/打包/测试参考边界。
- 不包含图编译、自动融合、后处理、NMS、CPU 回退。调用方可以按任意顺序把算子加入 `Program`，库只做单个算子的语义校验、必要的输入/输出布局转换、命令生成和提交。

## 已实现的基础类型

- `Device`：打开 render 节点、识别 SoC、分配 `Buffer`、创建逻辑 `Tensor`、在主机和设备之间搬运逻辑张量。`Buffer` 和 `Tensor` 是共享所有权的句柄，持有对设备上下文的引用。`Device::create_feature_tensor` 创建高层 API 使用的 FP16 特征张量；`write_feature/read_feature` 在 host NCHW FP32 与架构 aligned 布局之间转换。
- `Buffer`：页对齐的连续设备内存；通过带边界检查的 `write/read` 访问。驱动返回的 DMA 地址必须落在 32 位命令可寻址窗口内，否则显式报错。
- `Tensor`：逻辑形状、dtype 和 `TensorKind` 在接口中可见；Contiguous tensor 存普通行优先数据，Feature tensor 存一个 `[C][H][W]` FP16 样本的架构对齐 C2 布局。原始 `Device::write/read` 仅接受 Contiguous tensor；feature tensor 使用 `write_feature/read_feature`。
- 设备内存：BO 分配使用 profile 缓存属性并由 `Device`/`Program` 执行 `MEM_SYNC`（分配后 clean+invalidate，提交前 clean，提交后 invalidate）；`BufferState::user_size` 记录驱动允许同步的请求大小。
- 公开 host 工具：`Device::pack_feature_nchw_fp32` / `unpack_feature_to_nchw_fp32` 将单个 NCHW FP32 样本与内部 FP16 平面布局（Compact 或 Aligned）互转；`Device::pack_conv_weight_fp16`、`pack_depthwise_weight_fp16`、`pack_matmul_weight_fp16` 打包三种权重原生布局；`Device::pack_compact_c3_nchw_fp16` / `pack_conv_weight_c3_fp16` 打包首层 C=3 的 NHWC 紧凑输入与 C3 权重。`Device::compact_c3_storage_bytes` / `matmul_b_storage_bytes` 查询对应打包缓冲的 SoC 相关尺寸。它们只做 host 数据重排/类型转换；布局公式按 SoC 架构后端分派，RK356x 与 RK3588 均已支持。`Program::conv2d(input, weight_nchw, bias, output, attrs)` 进一步封装权重打包和 SoC 通道分块。
- 所有参数和分配错误在提交前抛出带 `ErrorCode` 的 `rknpu::Error`。

公开入口见 `include/rknpu/device.hpp` 和 `include/rknpu/program.hpp`。对 `yolo.cpp` 的只读算子需求审计见 `docs/yolo-operator-audit.md`。

## 公开运算接口（已实现）

`Program` 保存调用方按顺序加入的算子，并为每个操作生成命令/任务缓冲。当前支持：

```cpp
Program program(device);
program.conv2d(input, native_weight, output, conv_attrs);          // 无 bias
program.conv2d(input, weight_nchw, bias, output, conv_attrs);  // FP32 权重，库内打包/分块
program.conv2d_compact_c3(compact_input, h, w, compact_weight, output, attrs);
program.conv2d(input, native_weight, bias, output, conv_attrs);    // 可选 bias + 融合 SiLU
program.max_pool2d(input, output, pool_attrs);
program.upsample2x(input, output);
program.concat({&input_a, &input_b}, output);
program.split(input, {&output_a, &output_b});
program.binary(BinaryOp::Add, input_a, input_b, output);
program.sigmoid(input, output);
program.softmax(input, output);
program.pack_matmul_b_transposed(b_transposed, native_b);
// 内部 FP16 MatMul 编码器 detail::encode_fp16_matmul 目前未暴露为 Program 方法
program.submit();
```

约定：

- 特征输入/输出是 `Device::create_feature_tensor({C,H,W})` 创建的 Feature tensor；物理布局固定为该 SoC 的 aligned C2 布局。低层 `Program::conv2d` 接受调用方用 `Device::pack_*` 打包好的权重/bias `Buffer`；host-weight 重载接受 FP32 权重和 bias vector，由库内打包并在需要时按 SoC 计划做输入通道分块与部分和累加。
- `binary_broadcast` 支持 `[C,H,W]` 与紧凑 Contiguous FP16 `[C]` 向量的 per-channel 广播（Add/Mul/Div/Max）；broadcast Sub 暂不支持（硬件直接语义为 B-A）。
- `conv2d` 支持 dense/depthwise、可选 FP32 bias、可选融合 `siLU`（通过 `Conv2dAttrs::silu`）；普通 dense 路径支持 Wout=1，并通过内部补零/裁切支持 C=8 输入与 N=4 输出。`conv2d_compact_c3` 支持首层 C=3 紧凑 dense 路径（含 banding、N%8、可选 FP32 bias、可选融合 SiLU），不支持 depthwise。独立 `Program::silu`/`relu` 已实现（分别由 Sigmoid LUT + EW Mul、Sub 零缓冲 + EW Max 组合，纯 NPU）；Tanh 尚未实现。
- 公开 FP16 MatMul 仅接受 FP16 输入/权重并输出 FP16 Feature `[C=N,H=M,W=1]`（保存 `(A*B)^T`）；A 可为 normal `[M,K]`（`matmul_normal_a`）或 A-native Feature `[C=K,H=M,W=1]`（`matmul_native_a`）。单任务 A 输入上限 32KiB，编码器自动按 M 分块并拼接输出；已通过 41x400x64、400x400x64、400x400x400。之前公开的 FP32 输出 MatMul 和所有 FP32 测试已删除；库不提供 FP32 输出。
- `transpose_feature` 实现 Feature 逻辑转置（[C][H][W] → [T][C][1]），内部使用 4×4 块转置、C=16 块内置换 MatMul、Feature↔normal 转换和 line-notch 块网格重排；已验证到 C=400×400。
- `Device::reshape_feature` 提供 C 与 H*W 不变的零拷贝 Feature 视图；`Program::scale` 通过每通道广播 Mul 实现标量乘法，要求 C%16==0。
- 每次追加算子时校验逻辑形状、dtype、TensorKind 和几何；错误在提交前抛出，不产生任务。所有当前公开特征算子在同一 aligned 布局上衔接，因此不需要在算子之间插入设备侧格式转换命令；host 边界由 `write_feature/read_feature` 处理。
- `submit` 把已加入的算子放入一个任务/PC chain 提交。提交失败时，库清理/复位并报告错误；不自动回退 CPU。
- 不自动重排、删除或融合算子；带 bias 或融合激活是显式选择的算子形式。调用方拥有 Tensor/Buffer 的生命周期并决定缓冲复用；库管理命令缓冲、任务描述符和算子内部临时空间。

已实现的算子覆盖：FP16 Conv2D（dense/depthwise、bias、融合 SiLU、空间 tiling、权重流式、aligned 输入、C=3 compact）、MaxPool（PPU，C%4、矩形核≤8、stride、padding、宽度分带）、最近邻 2x Upsample、通道轴 Concat/Split、同形状及 per-channel 广播 Add/Sub/Mul/Div/Max、内部 FP16 MatMul（M 2..2047、K≤8192、N≤8192、C-feature FP16 输出）、以及 `[C][H][1]` 布局的纯 NPU Softmax。已实现独立 Sigmoid（DPU LUT + FP32→FP16 转换，无 CPU/PPU）、独立 SiLU（Sigmoid LUT + EW Mul）与 ReLU（Sub 零缓冲 + EW Max）、设备侧 MatMul B（B^T）打包原语、Feature↔normal 布局转换、逻辑 Feature 转置（`transpose_feature`）、单 head QK→Softmax→PV attention、按 YOLO11n 尺寸验证的多头 C2PSA attention 模块（qkv Conv→split/reshape→双 head attention→pe/Add/proj）、PSABlock residual/FFN、C2PSA wrapper 和 SPPF 完整块；尚未实现：AveragePool、Tanh、其他布局 Softmax、分组卷积等；YOLO11/26 已通过 yolo.cpp 的 RKNPU 后端在 RK3588 上端到端验证。未实现能力必须报 `Unsupported`。

RK3566 厂商 runtime 的 FP16 Softmax/Exp/ReduceMax 在 CPU 执行；本库以自定义多阶段 NPU 路径实现了 `[C][H][1]` 布局的 Softmax（PPU MaxPool + LUT Exp + depthwise 行 sum + EW 广播），QK+Softmax、Feature↔normal 转换、逻辑 Feature 转置和单 head QK→Softmax→PV 均已通过板端验证；完整 attention 仍需多 head 拆分/合并、Feature reshape、pe/add/proj 和标量缩放接入。

## 多 SoC 与多 NPU 架构

- 公共 API 不包含 SoC 细节。`Soc`、`DeviceInfo::soc`、`DeviceInfo::npu_cores` 和 `OpenOptions` 用于识别/覆盖与能力查询；设备树 compatible 是默认识别来源。
- 每个 SoC 提供 `Architecture` 后端（寄存器、数据布局、精度字段和硬件约束）和 `MachineProfile`/`PcChainSpec`（核心数、CBUF、PC 取指计数等）。通用 `Program` 只做任务/命令缓冲和 PC chain 组装；具体布局和寄存器序列在 `src/arch/<soc>/`。新增 SoC 不应修改通用算子或公共 API。
- RK3566/RK3568 共用 RK356x 后端，当前只在 RK3566 上验证。RK3588 已实现 C2=8 host 布局、FP16 MatMul、全部已实现算子（EW/Div、Concat/Split、Conv/depthwise/C3、MaxPool/Upsample、Sigmoid/SiLU/Exp、Softmax、layout 变换、B 打包）与三核并行调度并完成实机验证；输入通道分块计划与布局尺寸查询也由架构后端提供。
- `Program` 当前是一条线性任务链，`core_mask` 默认只使用一个核心。多 NPU 的计划是引入多条独立 `TaskChain` 的 `TaskPlan`，由调度层把链映射到核心/`subcore_task` 区间；卷积的输出通道或空间分块由编码器/tiler 产生互不重叠的链。跨链归约需要显式分阶段和同步，不能隐式拆分依赖链。调度属于独立层，不应写进算子编码器；公共 API 保持一次 submit 等待全部链完成。
- 驱动层当前实现厂商 `rknpu` DRM UAPI；主线 `rocket` 等不同 UAPI 需要单独的驱动后端。SoC 编码器不应依赖 UAPI 结构。

## 验证约定

- CPU 参考只在测试程序中存在，不进入库。
- 单算子测试使用 FP16 舍入后的操作数，在 CPU 上用 FP32 累加作为测试参考（这是测试工具，不代表库暴露 FP32 算子）；数值容差在卷积纵切片完成后冻结。
- 组合测试把多个算子放进同一个 `Program`，检查布局转换、临时空间复用、任务链和错误清理。
- YOLOv8/11/26 只作为形状和算子覆盖矩阵的来源，不成为库的专用接口；不修改 `yolo.cpp`。

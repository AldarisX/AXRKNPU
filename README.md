# AXRKNPU — 多 SoC RKNPU 通用算子库（RK3566 与 RK3588 均已实机验证）

最后更新：2026-12-30。
当前状态：**算子库开发中**；RK3566/RK3568 后端与新增 RK3588 后端均已实现主要算子；RK3588 已在实机验证（Orange Pi 5 Plus，rknpu 0.9.8），RK3566 的原有验证保持不变。RK3588 覆盖 C2=8 host 布局、FP16 MatMul（含 native-A K%16/N%8 补齐与三核并行）、逐元素 Add/Sub/Mul/Div/Max 与广播（含大尺寸通道并行）、Concat/Split、dense/depthwise/C3 卷积（含 band/tile、单/双 band 大输出通道切分和大输出转换的并行）、MaxPool、Upsample（通道组并行）、LUT Sigmoid/SiLU/Exp、Softmax（含行 max 与逐元素阶段通道并行）、layout 变换、MatMul B 打包（零补跳过与并行）和 1/2/3 核调度；yolo.cpp 的 RKNPU 后端已端到端验证 YOLOv8/YOLO11/YOLO26 共 9 个模型，后端不含 SoC 分支。只读监控工具 `rknpu_top` 及真实利用率需 root 读取 debugfs（见 [docs/npu-monitor.md](docs/npu-monitor.md)）。

**精度范围**：本库不提供通用 FP32 算子、FP32 张量输出或 FP32 测试；公开特征/矩阵算子使用 FP16。文档中的 FP32 仅指硬件必需的累加、Conv 静态 bias、LUT 内部中间缓冲、host 打包/参考转换边界。

本项目是独立的 C++17 RKNPU 算子库，**不修改、不接入、不依赖 `yolo.cpp`**。YOLOv8、YOLO11、YOLO26 用于确定需要覆盖的张量算子和形状范围，不是库的专用接口。库不包含 `.pt`/`.rknn` 加载、整图编译器、检测头解码或 NMS；如何组织算子由调用方决定。

## 当前已经实现

- 独立 DRM 设备层：打开 RKNPU 节点、分配/映射 BO、创建设备逻辑张量、读写缓冲、提交任务。自动打开时优先使用 `/dev/dri/card*`，不可用时回退到 `/dev/dri/renderD*`。不链接 `librknnrt.so`。所有分配在映射后清零，避免硬件读取未初始化的行/原子填充区域；清零后立即用 `MEM_SYNC` 做 clean+invalidate。 RK3566 的 BO 使用 profile 中的厂商标志 `0x403`（任务缓冲另加 kernel mapping `0x8`）和 `core_mask=1`。
- SoC 识别与能力：从设备树 compatible 自动识别 RK3566/RK3568/RK3588；`OpenOptions` 可显式指定节点或 SoC；`DeviceInfo` 暴露 `soc`、`npu_cores` 等能力。RK3588 profile 声明 3 个 NPU、12 个 CBUF bank，并使用 `subcore_task[]` 路由 1/2/3 核任务。
- `Program`：生成任务描述符和 PC-chain 命令缓冲，支持单任务和一次提交内的多任务链；PC chain 参数由 SoC 后端提供。提交失败会标记当前设备上下文失效，后续提交在发起 ioctl 前报错，避免重复挂起。算子编码器可以为一个 Program 生成多条独立 band/tile 任务，并用 `ParallelScope` 标记并行组；`Program::submit` 会把并行组轮询分配到 1/2/3 个 NPU 核，组间以同步屏障隔离依赖。调度器不会在 PPU 任务后立即开始并行组，避免切片末端触发 PPU 复位。若最后一个任务是 RK3566 PPU 任务，`Program::submit` 会在提交成功后自动执行驱动复位，避免下一个非 PPU job 挂起。
- 公开 FP16 MatMul：`Program::matmul_normal_a`（A 为连续 normal `[M,K]` FP16）与 `Program::matmul_native_a`（A 为 Feature `[C=K,H=M,W=1]`，硬件按 A-native `[K/4][align4(M)][4]` 读取，A[m][k]=Feature[k][m]）。B 为 native `[N/8][K/16][8][16]`；结果只写 FP16 Feature `[C=N,H=M,W=1]`（`[N/4][align4(M)][4]`，保存 `(A*B)^T`，即逻辑 `output[n][m]=(A*B)[m][n]`）。支持 `M=2..16384`、`K` 为 16 倍数、`N` 为 8 倍数；已验证 normal/native A、`4x64x32`、`8x64x32`、`16x128x64`、`4x32x16`、`6x32x16`（M 非4倍数）、`64x256x128`、`400x32x400`、`400x400x64`、`400x400x400` 以及双任务链。单数据 bank 时 CNA 对 A 的读取上限约 32KiB（实测 M=40,K=400 通过、M=41 起错误）；编码器现在按 B 权重占用在 8 个 CBUF bank 之间为 A 分配数据 bank（normal A 最多 7 个、每 tile 最多 2047 行且受 bank 容量限制；A-native 保守限制为 2 个数据 bank），每个 tile 写临时 Feature 后由 DPU 行拷贝拼回完整输出。输出逻辑形状仍为 `[C=N,H=M,W=1]`，但编码器把 M 维展开成宽 W 的等价几何写入（单 tile 用 W=M，分块时选保持最小 tile 数的最大 W 因数），DPU 写吞吐提升约 3–5 倍。MatMul B native 布局与 1x1 dense 卷积权重布局完全一致，因此 1x1 卷积可直接复用 MatMul B 打包结果。没有 FP32 MatMul 输出路径。
- 内部稠密 FP16 卷积编码器：输入 `[C/4][H][W][4]`（支持 Compact 或 Aligned 平面）、权重 `[N/8][C/16][tap][N0=8][C0=16]`、输出 `[N/4][align4(Hout*Wout)][4]`，均为 FP16。Aligned 输入通过 CNA `0x1080=align4(H*W)` 的 surface stride 读取，已在 5x5/7x7 的 dense 和 depthwise 上验证；需要空间 band tiling 且平面非 4 倍数的 H=65、W=65、C=32、N=8 也已在 compact 和 aligned 两种输入下通过（此前该用例的误差被确认为测试参考使用未舍入 FP32 输入所致，已修正参考为 FP16 舍入值）。普通 dense 路径支持 `kernel <= 7`、stride、padding、`Wout >= 1`、`C` 为 16 的倍数或 `C=8`、`N` 为 8 的倍数或 `N=4`、可选每输出通道一个 FP32 的 bias、可选融合 SiLU 激活，并支持大特征图的空间 band tiling 和超 bank 权重的流式加载。SiLU 默认通过 DPU LUT、两个 LUT loader 任务、FP32 中间缓冲和最后的 FP32→FP16 转换任务实现；`Conv2dAttrs::silu_scaled` 提供省流量的缩放路径：调用方先把权重和 bias 乘 `kSiluScaledWeightScale`（1/22.13043），编码器改用 `silu_lut_scaled.hpp` 的 `256*SiLU(22.13043*u)` 表并让 DPU 直接写 FP16 中间缓冲，随后默认用每通道广播 Mul 乘回 `kSiluScaledRestore`（精确的 `1/256`，half `0x1c00`）得到最终 FP16 输出；也可设 `silu_scaled_keep` 跳过 Mul，让输出保持约 256 倍，由消费者把 `kSiluScaledRestore` 乘进输入权重。F≈22.13 让恢复倍率为精确的 2 的幂，且正区间硬件延伸段斜率与表内一致。该路径要求 `silu=true`、无 residual Add、`N%16==0`、`N/H/W<=8192`，且需调用方自行保证缩放后的中间值不溢出 FP16（FP16 中间值可表示 SiLU 幅值到约 256，表节点覆盖约到 x≈128；测试图像实际最大约 110）；`test_silu_scaled` 中 dense/depthwise/C8/compact 最大绝对误差约 6.8e-3，高幅值（到 150）约 0.25，两段卷积 keep 链约 2.0e-3。精度与限制见 `docs/register-atlas.md`。`Program::conv2d_add` 可把同形状 FP16 残差的 Add 融进最后的 DPU 阶段：SiLU 路径在 FP32→FP16 转换任务里用 EW_RDMA 相加（要求 `H*W` 是 4 的倍数，避免 FP32 中间与 FP16 残差的平面 gap 不一致）；无 SiLU 路径在卷积 band 任务的 EW 阶段直接读残差（支持非对齐 `H*W` 和空间 band）。当前要求 dense、带 bias、`C=8` 或 `C%16==0`、`N%8==0`；depthwise 与 N=4 低通道输出路径不支持残差融合。
- 首层 **C=3 紧凑通道卷积**（RK3566 CNA compact mode）：`Device::pack_compact_c3_nchw_fp16` 把 NCHW FP32 `[3][H][W]` 打包成 NHWC FP16，每行按 `ceil(3W/4)` 个 4-lane 组存储（尾部零填充）；`Device::pack_conv_weight_c3_fp16` 把 `[N][3][K][K]` 权重打包成 `[N/8][K*K][8][4]`（通道 3 补零）；`Program::conv2d_compact_c3` 生成 CNA compact 任务并输出普通 N 通道 Feature tensor。已验证 `20x5 K1 N8`、`20x20 K1 N8`、`20x20 K3 s2 p1 N8`、`8x8 K3 N16`、`5x3 K3 Wout1 N8`，以及会触发 CBUF banding 的 `320x128 K3 s2 p1 N8`，结果均与 CPU 逐元素一致（最大误差 0，测试使用 FP16 舍入后的参考）。当前 compact 路径支持 dense、可选 FP32 bias 和可选融合 SiLU（YOLO 首层形态）；depthwise 组合会返回 Unsupported。`test_fp16_conv_c3` 另覆盖 bias-only、bias+SiLU 和 SiLU-only，SiLU 最大误差约 5e-4。
- 低通道 dense 尾部（YOLO11/26 必需）：`C=8` 输入和 `N=4` 输出通过设备侧补零/裁切支持。权重打包器把 `C=8` 补到16通道、`N=4` 补到8输出；编码器用 DPU channel copy 把 C8 输入拷入 C16 临时特征（补零通道权重为0），运行标准 C16/N8 conv，N=4 时再拷贝前4个输出通道并自动补齐 bias；支持 bias 和融合 SiLU。`test_conv_lowc` 覆盖 C8→N16/N8、C16/C32→N4、bias、SiLU 及 C8→N4 组合，最大误差约 2.7e-3（SiLU）或 0（其余）。
- 内部 FP16 depthwise 卷积编码器：输入/输出布局同上（输入支持 Compact/Aligned），权重 `[C/16][tap][C0=16]`；支持 `C` 为 16 的倍数、可选 FP32 bias、可选融合 SiLU 激活、空间 tiling 和权重流式加载。已验证 C=16/32 的 3x3 s=1 p=0/p=1 以及 C=32 的大特征图 banded 情形。
- 内部 FP16 MaxPool 编码器（RK3566 PPU）：输入/输出为 C2=4 平面布局，输入平面按 `align4(H*W)` 对齐、输出按 `align4(Hout*Wout)` 对齐；支持方形 3x3/5x5 核、stride 1/2（以及当前验证范围内的其他 stride）、boundary padding 和可选的 C%16 通道对齐。PPU 单任务有宽度限制：3x3 输出条带最多 32 列、5x5 最多 16 列、输入条带最多 32 列；宽池化会自动拆成水平条带，并用 `NOTCH_ADDR = full_wout - strip_width` 写回完整输出平面。
- 内部 FP16 最近邻 2x Upsample 编码器（RK3566 DPU）：每个 C2=4 通道组一个 DPU-only RDMA 任务。输入布局 `[C/4][align4(H*W)][4]`，输出布局 `[C/4][4*H*W][4]`；使用 unpooling 2x2 配置，每个输入像素在 2x2 输出块中复制。已验证 H=4/5/8/32、C=16/32/64、非方形 3x7，以及 Upsample→Conv1x1 的链式布局。
- 内部 FP16 Concat/Split 编码器（RK3566 DPU）：在 C2=4 平面布局上按通道轴拼接或切分。每个输入（Concat）或输出（Split）对应一个 DPU-only RDMA 拷贝任务，每个任务体为 69 word，`enable_mask/op_enable=0x18`、`int_mask=0x300`。输入支持紧凑 `[C/4][H*W][4]` 和 aligned `[C/4][align4(H*W)][4]` 两种平面 stride（aligned 输入会在 RDMA `0x504c` 写入 gap），输出使用 aligned stride；当 H*W 是 4 的倍数时两者相同。当前要求各段通道数为 16 的倍数。
- Per-channel 广播（RK3566 DPU EW）：`Program::binary_broadcast(op, a, channel_vector, output)` 对 `[C,H,W]` 特征与紧凑 FP16 `[C]` 向量做广播，`channel_vector` 必须是 **Contiguous** 向量而非对齐 `[C,1,1]` Feature。已验证 Add/Mul/Div/Max（Div 最大误差约 3.3e-4，其余精确）；硬件直接 broadcast Sub 的语义是 `B-A`，`A-B` 尚未实现（需要 identity-conv 展开或取反），API 对 Sub 返回 Unsupported。B 紧凑布局的 plane stride 为 8 字节；使用对齐 `[C,1,1]` Feature 时只有第一个 C2 组正确。
- 内部 FP16 逐元素 Add/Sub/Mul/Div/Max 编码器（RK3566 DPU EW）：两个同形状输入运算后写入输出，三者均为 `[C/4][align4(H*W)][4]` 布局，当前要求 `C % 16 == 0`。整个通道数由一个 DPU-only 任务完成；`0x4070` 区分运算：Add/Sub `0x100002d0`、Mul `0x100002c4`、Div `0x100003d8`、Max `0x100002c0`。Sub 使用 `0x4040=0x42,0x4048=0xbc000000`，硬件语义为 second-first，编码器交换地址以提供 A-B；Div 使用 `0x4010=0x24000002,0x5044=0xc041`。第二操作数通过 DPU_RDMA 的 EW 字段读取，`0x504c` 写入 align4 平面的尾部 gap。
- 空间 tiling 与权重流式加载：CNA 的 weight banks 只是流式缓冲，权重可以超过剩余 bank；feature 超过 7 个数据 bank 时按输入行切 band，并使用全尺寸输出平面 stride、band 指针偏移和 `WEIGHT_REUSE` 位。流式加载时每个输出通道组（dense 为 8 个输出通道，depthwise 为 16 个通道）的权重块必须能放进 weight banks，编码器会按需预留 weight banks（例如 C=512/K=3 的 8 通道块为 73728 B，需要 3 个 weight bank，feature 相应多切一个 band），避免 CNA 权重流式读取越界导致任务超时。融合 SiLU 时 LUT loader 只发一次，所有 band 写入同一个全尺寸 FP32 中间缓冲，最后发一个全尺寸转换任务。
- 公开 host 布局/权重打包 API：`Device::pack_feature_nchw_fp32` / `unpack_feature_to_nchw_fp32` 在 `FeatureLayout::Compact` 和 `Aligned` 之间转换单个 NCHW FP32 样本与内部 FP16 平面布局；`pack_conv_weight_fp16`、`pack_depthwise_weight_fp16`、`pack_matmul_weight_fp16` 完成 dense/depthwise/MatMul 权重原生布局打包。转换由 Device 所属 SoC 的架构后端分派，未实现的 SoC 报 `Unsupported`；它们只做 host 数据重排/类型转换，不是 CPU 算子回退。
- 公开 `Program` 高层算子 API：`Device::create_feature_tensor` 分配 FP16 `[C][H][W]` 特征张量（物理布局由库固定为该架构的 aligned C2 平面），`Device::create_feature_view(buffer, shape, offset)` 在已有 Buffer 的 16 字节对齐偏移处创建零拷贝 Feature 视图（不分配、不生成设备任务；视图的 `write/read` 与所有设备算子都使用偏移后的基址，缓存维护仍作用于整个底层 BO），`Device::reshape_feature` 提供同 C、同 H*W 的零拷贝 Feature 视图，`Device::write_feature` / `read_feature` 完成 host NCHW FP32 与该布局之间的转换；`Program` 提供 `conv2d`（dense/depthwise、可选 bias、可选融合 SiLU）、`conv2d_add`（dense、带 bias、可选 SiLU + 同形状 FP16 残差 Add；限制见上）、`max_pool2d`、`upsample2x`、`concat`、`split`、`binary`（Add/Sub/Mul/Div/Max）、`sigmoid`、`silu`、`relu`、`softmax`、`scale`、`feature_to_normal`、`normal_to_feature`、`transpose_feature`、`matmul_normal_a`、`matmul_native_a`；`Device::reshape_feature` 提供零拷贝 Feature 视图。所有公开算子均为 FP16，无 FP32 MatMul 输出。权重和 bias 由调用方通过已有 `Device::pack_*` 打包成 Buffer 后传入。特征张量在高层 API 中统一使用 aligned 布局，调用方不需要管理每步物理布局；原始 `Device::write/read` 会拒绝 feature tensor，避免误按逻辑字节读写。
- 独立 Sigmoid LUT 激活（RK3566）：`Program::sigmoid` 接收 aligned Feature tensor，使用两个 584-word LUT loader（LE/LO 各 514 项）、一个 DPU-only LUT 任务（输出 FP32 LUT 域中间缓冲）和一个 DPU RDMA 的 FP32→FP16 转换任务，全程不使用 PPU 或 CPU。已验证 C=4/8/16/32、H=W=5/6/8、H4W8 等形状，Sigmoid 与 CPU 最大误差约 5e-4。LUT 表与配置位于 `src/arch/rk356x/sigmoid_lut.hpp`。
- 独立 SiLU/ReLU（`Program::silu` / `Program::relu`）：全部由纯 NPU 原语组合实现，要求 aligned Feature 且 `C%16==0`。`silu(x)=x*sigmoid(x)` 用 Sigmoid LUT 写内部临时缓冲，再发 EW Mul；`relu(x)=max(x,0)` 用 `Sub(x,x)` 生成零缓冲，再发 EW Max。已验证 C=16/32、H8W8/H5W5/H4W4，SiLU/ReLU 均 0 mismatch；`C=8` 返回 Unsupported。Tanh 仍未实现（YOLO 当前图不需要）。

- 自定义 Exp LUT：通过与 Sigmoid 相同的 DPU-only LUT 管线，使用自研 Q15 Exp/Exp2 表；实测 LUT 节点映射约为 LE `x=-6.31104+0.01232895*i`（x≤0）、LO `x=0.000102+0.01232865*i`（x≥0），`Exp` 在 x∈[-6,0] 板端最大绝对误差约 1.1e-3（相对误差 <0.7%）。表在 `src/arch/rk356x/exp_lut.hpp`；`exp2_lut.hpp` 存 `exp(2*x)`，供 Softmax 直接把 `x/2` 映射为 `exp(x)`，省去平方 pass。
- 纯 NPU Softmax（RK3566）：`Program::softmax(input, output, scale=1)` 对 `[C][H][1]` Feature tensor 的每个通道沿 H 做 FP16 Softmax，可选正 scale 直接计算 `softmax(scale*input)`；要求 C%16==0、H≤1022。实现完全在 NPU 上：先把每通道的 H 拆成 `[h',w']`（w'≤32）二维 Feature，用链式 PPU MaxPool（8x8，同时缩小两维）求行 max，在小的 `[C,1,1]` max 上取负并压成紧凑向量；广播 Add 一次完成 `input - max`；`scale/2` 广播 Mul（`scale==2` 时该因子为 1，直接跳过）；Exp2 LUT 直接输出 `exp(scale*(input-max))`（不再做平方）；用全 1 的 3x3 depthwise（stride 3）二维归约求 sum；广播 Div 直接写输出。全张量 EW/LUT 阶段把等价的 `[C,h,1]` 内存看作 `[C,1,h]`，避免 W=1 时 DPU 吞吐下降约 4 倍的问题。全局 `scale` 折叠进 `scale/2` 因子，attention 不再单独发全张量 `Program::scale`。C=16/32、H=1..400 以及 attention 尺寸 C=400,H=400 已验证，最大绝对误差约 9e-4（C=400,H=400 约 8.2e-5），通道和误差约 8.9e-4；完整 `ctest` 含 `test_softmax`。
- 设备侧 Feature↔normal 布局转换：`Program::feature_to_normal` 将 Feature `[C][H][W]`（按 `t=h*W+w` 展平为 T 行）写成连续 normal FP16 `[T][C]`；`Program::normal_to_feature` 写回 Feature。要求 `C%16==0`、`1<=T<=8192`；支持非4倍数 T（显式使用对齐平面 stride）。feature→normal 每 token 发一个 DPU 任务（RDMA 输入 `W=1,H=1,C=C` + surface notch `(align4(T)-1)*8`，输出 `W=C/4,H=1,C=4`）；normal→feature 每4通道组一个任务（RDMA 输入 `W=1,H=T,C=4` + line notch `((C-4)/4)<<19`，输出 `W=1,H=T,C=4`）。已验证 C=32/T=5/6/400、C=400/T=4 双向及往返，错误场景返回 InvalidArgument/Unsupported。
- 设备侧逻辑 Feature 转置：`Program::transpose_feature(input, output)` 将 Feature `[C][H][W]`（T=H*W）转置为 Feature `[T][C][1]`，满足 `out[t][c]=in[c][h][w]`。要求 `C%4==0`、`T%4==0`、`2<=blocks<=16384`（blocks=(C/4)*(T/4)）。实现为 4×4 块转置：把连续的 4 个块合并成 64 值 super-row，用 64×64 块对角置换 MatMul（A 可使用最多 7 个数据 bank）一次转置多个块，再用 `T/4` 个 DPU strided copy 写回 `[T][C]` Feature；当 `T/4` 不能被 4 整除时退回 16×16 块 MatMul + 分块 scatter。已验证 `16x16`、`4x4x2`、`32x8x2`、`64x64`、`64x400`、`400x400` 全部逐元素一致；400×400 当前约 1.8 ms（宽输出 MatMul 把 grouped MatMul 从约 2.8 ms 降到约 0.8 ms）。
- 完整单 head attention 纯 NPU 链路验证（`test_layout_transform`）：Q Feature→`feature_to_normal` 得到 Q^T normal→`pack_matmul_b_transposed` 打包 native B(q)→A-native K Feature × B(q) 的 FP16 MatMul 得到分数 Feature→`Program::softmax` 得到 P；再 `transpose_feature(P)` 得到 P^T 方向 Feature（A-native 解释为 P），`transpose_feature(V)` + `feature_to_normal` 得到 v normal，打包 B=v^T，最后 `matmul_native_a(P_T, v^T, out)` 得到 `C=hd,H=queries` 的 attention 输出。T=64/400、dim=32、hd=64 均通过：概率最大误差约 `7.4e-5`/`1.2e-5`，输出最大误差约 `7.4e-5`/`1.7e-5`。C2PSA 多 head、Feature reshape、pe/add/proj 及 yolo.cpp RKNPU 后端接线已由 `test_attention_block`、`test_sppf_block` 和端到端模型测试覆盖。

- 轻量 Feature reshape：`Device::reshape_feature(feature, shape)` 返回零拷贝 Feature 视图，仅允许 C 与 H*W 不变（典型 `[C][20][20]` ↔ `[C][400][1]`），不含设备任务；已验证 reshape 后数据一致且可直接作为 `Program::relu` 输入，非法 shape 报 InvalidArgument。
- 标量乘法：`Program::scale(input, scalar, output)` 将 FP16 标量通过内部每通道广播向量（Mul）应用，要求 aligned Feature 且 `C%16==0`；已验证 C=16 不产生误差，C=8 报 Unsupported。
- C2PSA 多头 attention 模块集成验证（`test_attention_block`）：按 yolo11n 尺寸（C=128,nh=2,kd=32,hd=64,H=W=20,T=400）顺序执行 qkv 1×1 Conv+bias+SiLU → split 6 路 → reshape 视图 → 每 head qk MatMul → scale(1/sqrt32) → Softmax → P/V 逻辑转置 → PV（MatMul 自动分块） → concat → pe depthwise 3×3+bias+SiLU → Add → proj 1×1 Conv+bias+SiLU。各阶段与 CPU 参考 0 mismatch：qkv 最大误差约 4.2e-4，两个 head attention 约 8.8e-5/9.1e-5，pe 约 3.2e-4，Add 为 0，proj 约 3.2e-4。

- YOLO 外围块与 hardening 回归（`test_sppf_block` / `test_attention_block`）：按 yolo11n 尺寸完成 SPPF 完整块（C=256×20×20 → cv1 1×1 C128+bias+SiLU → 3 次 MaxPool 5×5 s1 p2 → concat 4 分支 C512 → cv2 1×1 C256+bias+SiLU），各阶段与 CPU 参考 0 mismatch（qkv/cv 卷积最大误差约 3.5e-4，MaxPool/concat 0）；另补 MaxPool 5×5 s1 p2 的 C128/20×20、C256/40×40 与 Upsample2x 的 C256/20×20、C128/40×40、C64/80×80 大形状，全部 0 mismatch。`test_attention_block` 还验证了 PSABlock 的 residual add1、FFN Conv1×1(SiLU)+Conv1×1(无 SiLU)、add2，以及 C2PSA wrapper 的 cv1→split→内层块→concat→cv2 数据流。

- 设备侧 MatMul B 打包（RK3566 DPU strided copy）：`Program::pack_matmul_b_transposed` 将连续 FP16 `[N,K]`（即 B^T normal）转换为 native B `[N/8][K/16][8][16]`。使用 `RDMA_SRC_DMA_CFG` 的 line notch `(K/4-4)<<19` 和 `SURF_NOTCH=-(14*K)`，按 N-group 发 DPU-only 拷贝任务；已验证 K=16/32/64/128、N=8/16/32，并与 host 权重打包结果逐字节一致；它是内部 FP16 MatMul 的 B 布局原语。这是 attention/Softmax 动态 B 布局转换的第一个公开原语。
- SoC 架构后端：`src/ops/` 只做通用分发，RK3566/RK3568 的寄存器/布局编码位于 `src/arch/rk356x/`，RK3588 位于 `src/arch/rk3588/`。通用 `Program` 不包含具体 SoC 的寄存器值。
- Host-weight 卷积与 SoC 分块：`Program::conv2d(input, weight_nchw, bias, output, attrs)` 和 `conv2d_add(...)` 接受 FP32 权重/偏置，由库按当前 `Architecture` 打包；需要时通过 `Architecture::conv2d_channel_plan` 对输入通道分块并在库内完成 split、逐块卷积、Add 累加和最终 SiLU/residual。`Device::compact_c3_storage_bytes` / `matmul_b_storage_bytes` 查询 SoC 相关缓冲尺寸；`Device::create_feature_channel_view` 按通道原子创建零拷贝 Feature 视图；`Device` 还提供 `supports_scaled_silu`、`supports_conv2d_add`、`matmul_b_as_conv_weight_supported` 能力查询，供调用方选择优化路径。
- RK3588 原生 INT8 原始卷积（实验性）：`Program::conv2d_int8` 以 signed int8 输入和权重执行 dense 3×3、stride 1/2、pad 1 卷积，写出 raw INT32 Feature（C2=4）；输入使用 C2=16、权重使用 32×32 的 oc/ic 组布局，逻辑通道按 32 补齐。`Device` 提供 `supports_int8_conv2d()`、`int8_feature_storage_bytes` / `int32_feature_storage_bytes` / `int8_conv_weight_storage_bytes`，以及 `pack_int8_feature_nchw` / `pack_conv_weight_int8` / `unpack_int32_feature_nchw`。编码器复用空间 band 与权重流式加载，保证每个 int8 task 至少 4 行输入，并为 int8 权重流额外预留一个 CBUF bank；已验证 C/N 为 8/16/48/64/80/256/320/384/512/576、stride 1/2、YOLO 的 16→32@320×320 s2 与 384→576@40×40 s2 等形状，raw INT32 与 CPU int64 参考逐元素一致。零点、尺度和反量化由调用方负责。
- 已通过的板端测试（含 `test_softmax` 对 C=16/32、H=1..400 及 C=400,H=400 attention 尺寸的纯 NPU Softmax 精度验证，最大绝对误差 <9e-4）：1x1 卷积 `4x4,C=16,N=8`；3x3 stride=1、无 pad、`5x5,C=16,N=8`（最大误差约 6.0e-5）；3x3 stride=2、pad=1、`7x7,C=16,N=8`（最大误差约 5.4e-5）；aligned 输入的 5x5/7x7 dense/depthwise 卷积；dense 3x3 N=16 带 bias、depthwise C=16/C=32 带 bias；dense/depthwise 卷积融合 SiLU；8 个 tiling/流式形状；16 个 MaxPool 形状；8 个 Upsample 形状；Upsample→Conv1x1 链；10+2 个 Concat/Split 形状（含 5x5 aligned 变体）；16 个 Add/Sub/Mul/Div/Max 形状。另有 `ppu_cleanup` 回归测试、`layout_packing` host 测试，以及 `program_api` 端到端测试（高层 API 的 conv+bias+SiLU、depthwise、5 种 binary、Add→MaxPool 链、upsample2x、concat/split、B-pack；重复提交、重写输入后再次提交、`Program::clear` 后复用，以及不支持几何/错误 dtype 的拒绝路径，还有 conv→MaxPool→Upsample→Split→Add→Conv 的六算子特征链验证、多种形状的 Sigmoid 与 SiLU/ReLU 验证、Exp/Exp2 LUT 回归、设备侧 B 打包验证和 per-channel 广播 Add/Mul/Div/Max 验证）。这些测试全部使用自研命令、自建输入/权重和 CPU 参考，不使用模型文件；其中 `test_fp16_conv_c3` 覆盖 compact C3 的多种几何与 banding，`test_conv_lowc` 覆盖 C=8 输入/N=4 输出的低通道 dense 卷积，`test_fp16_matmul` 覆盖公开/内部 FP16 MatMul 的 normal/native A（含 M=6 对齐平面对齐、M/K 自动分块）与 C-feature FP16 输出，`test_layout_transform` 覆盖 Feature↔normal 双向转换、逻辑 Feature 转置和完整单 head QK→Softmax→PV attention 链路，`test_attention_block` 覆盖 C2PSA 多头 attention 模块（qkv Conv→split/reshape→双 head attention→pe/Add/proj）、PSABlock residual/FFN 与 C2PSA wrapper 并与 CPU 分阶段对齐，`test_sppf_block` 覆盖 SPPF 完整块（大 C MaxPool+concat+conv）并与 CPU 对齐；`test_feature_view` 覆盖 Buffer/Feature 偏移视图的 host 读写、binary/conv 输出写入视图以及非法偏移拒绝；`test_conv_add` 覆盖 `conv2d_add` 的 dense SiLU/no-SiLU、C=8 输入、非对齐 no-SiLU、分 band 形状，以及未对齐 SiLU 和 depthwise 的拒绝路径；`test_silu_scaled` 覆盖缩放 SiLU 的 dense/无 bias/depthwise/C=8 输入/compact C3、高幅值和拒绝路径；`test_npu_monitor` 为 host 侧监控解析/采集/渲染测试。RK3588 侧还验证了 `test_rk3588_host`、`test_rk3588_matmul`（含 1/2/3 核及 N=400/K=400 补齐形状）、`test_rk3588_conv`（含 host-weight 单块/分块用例、N=4/8、C=80、C=256/C=512 大 C）、`test_rk3588_int8_conv`（raw INT8→INT32 的多 band、权重 bank 余量、低通道和多 band 形状）、`test_rk3588_pool`、`test_rk3588_ew`、`test_rk3588_copy`、`test_rk3588_softmax`、`test_rk3588_layout` 和架构 host 分块/尺寸查询测试。

公开高层 API 已覆盖当前已验证算子；`src/fp16_*_internal.hpp` 和 `src/ops/` 中的内部入口仍供测试/调试直接使用。调用方仍需负责权重/bias Buffer 的生命周期、输出 tensor 的分配与复用，以及构建多算子 `Program`。

## 公开 API 示例

```cpp
#include "rknpu/device.hpp"
#include "rknpu/program.hpp"

rknpu::Device device = rknpu::Device::open();
rknpu::Tensor input = device.create_feature_tensor({16, 5, 5});
device.write_feature(input, input_nchw_fp32);          // host NCHW FP32

auto weight = device.pack_conv_weight_fp16(weight_nchw, 16, 16, 3);
rknpu::Buffer weight_buffer = device.allocate(weight.size() * 2);
weight_buffer.write(weight.data(), weight.size() * 2);

rknpu::Tensor output = device.create_feature_tensor({16, 5, 5});
rknpu::Conv2dAttrs attrs;
attrs.kernel = 3; attrs.pad_top = attrs.pad_bottom = 1;
attrs.pad_left = attrs.pad_right = 1;
attrs.silu = true;

rknpu::Program program(device);
program.conv2d(input, weight_buffer, output, attrs);
program.submit();
auto output_nchw_fp32 = device.read_feature(output);
```

高层特征算子要求 `Tensor` 由 `create_feature_tensor` 创建；权重/bias 的 Buffer 尺寸与原生布局由对应 `pack_*` 函数生成。`Program` 会校验形状并在发射任何任务前拒绝不支持的几何。

## 关键硬件结论

详细证据、寄存器公式和限制见 [docs/register-atlas.md](docs/register-atlas.md)。最影响实现的结论：

- 这些寄存器值、位域和布局都是 **RK3566 的证据**，不能直接套用到 RK3588；多 SoC 的代码边界和 RK3588 已知差异见 [docs/architecture.md](docs/architecture.md)。
- RK3566 与 RK3588 的 CNA/CMAC/ACCU 字段位置不同。FP16 路径：CNA `CONV_CON1=0x220`，CMAC `0x200c=0x2001`，ACCU `0x300c=0x2000`，FP16 输出的 DPU `DATA_FORMAT=0x48000002`。
- RK3566 FP16 稠密卷积的特征块是 `C2=4`，不是 RK3588 常见的 8；输出同样是 `C2=4`，且每个输出通道平面按 4 像素对齐。
- FP16 MatMul 的 CNA grains：normal A 时为 `min(M,18)`，native A 时 `data_h=1` 所以 grains=1；A-native 使用 `0x1028=data_w`、`0x102c=data_w*data_h`。C 输出为 FP16 Feature：DPU `0x4010=0x48000002`、`0x4024=8*align4(M)`、`0x40c0=16*align4(M)`、notch=0。
- RK3566 厂商 runtime 的 FP16 Softmax（axis=1、axis=3、C=1 等形状）均未产生 NPU 提交，实际在 CPU 上完成；本地参考栈同样将 Softmax 留在 CPU。当前没有找到可用的 softmax/exp/reduction 硬件路径。
- 已验证的 FP16 卷积权重排序是 `[N/8][C/16][tap][N0=8][C0=16]`；MatMul 权重为 `[N/8][K/16][N0=8][K0=16]`。
- `FEATURE_GRAINS` 在已测试的稠密 FP16 卷积上符合  
  `min(Hin, stride_y + kernel_height + stride_y * floor(16 / Wout))`，`Wout>=2`。输出宽度为 1 的特殊规则仍未处理。
- 无 bias 时任务可用 `enable_mask/op_enable=0xf`（CNA/CMAC/ACCU/DPU）；带 bias 时额外启用 DPU_RDMA（`0x1f`），bias 是每输出通道一个 FP32 值。当前卷积不需要量化系数流。
- 设备分配必须清零：驱动复用物理页时不会保证未使用区域为零，而 CNA/DPU 会读取行/原子填充区域；一次未初始化尾部曾导致任务超时。现在 `Device::allocate` 在映射后清零整个 BO。
- 厂商 runtime 使用 `card1` 节点、cacheable BO（`flags=0x403`）和 `MEM_SYNC`。本库此前用 flags=0 且未做 sync，导致 NPU 偶尔读不到 CPU 刚写的任务/输入数据：表现为 task counter 0、提交超时，甚至让后续 job 持续超时。现在分配时使用 profile 的 `mem_alloc_flags`（RK3566=`0x403`）和 `mem_core_mask=1`，并在清零后 `MEM_SYNC` clean+invalidate。缓存维护现在放在 host 访问边界：`Buffer::write` 写入后做 `kMemSyncToDevice`（0x1），`Buffer::read` 读取前做 `kMemSyncFromDevice`（0x2）；`Program::submit` 不再每次遍历全部 retained 权重和激活做 sync。命令缓冲按 Program 缓存，任务未变化时不再重复分配、清零、clean 整个命令流，只重写任务描述符。`BufferState::user_size` 保存驱动实际允许 sync 的请求字节数（页对齐后的分配大小会被 `MEM_SYNC` 拒绝）。修复后完整 `ctest` 连续两次通过，且后续卷积正常。
- RK3566 PPU 的单任务宽度限制（输出 3x3≤32 / 5x5≤16，输入≤32）以及水平分带规则已由厂商抓取和板端探测确认；分带使用 `NOTCH_ADDR = full_wout - strip_width`，本库的分带参数与厂商 K3/K5 大宽度抓取一致。
- 如果 job 以 PPU 任务结尾，提交完成后必须复位 NPU，否则下一个非 PPU job 会超时；本库在 `Program::submit` 中自动执行驱动 `ACT_RESET`，并验证了 PPU 后接非 PPU 任务以及 `ppu_cleanup` 回归测试。当前内核的 `rknpu` 是 builtin，不能用 `rmmod` 重载。
- FP16 Add/Sub/Mul/Div/Max 使用单任务 DPU EW 路径：`0x4070=0x100002d0`（Add/Sub）/`0x100002c4`（Mul）/`0x100003d8`（Div）/`0x100002c0`（Max）；第一操作数在 DPU_RDMA `0x5018`，第二操作数在 `0x5038`，`0x5034=0x40000004`、`0x503c=align4(P)*8-8`、`0x5040=align4(P)*8`。关键点是输入平面为 align4 布局，RDMA 默认紧凑步进；`0x504c` 必须写入 `(align4(P)-P)*8` 的平面 gap（P=25 时为 24），否则第二组起的通道会按紧凑布局错位 3 像素。Sub 的硬件语序是 second-first（编码器交换地址）；Div 的 `0x4010=0x24000002`、`0x5044=0xc041`。
- FP16 Concat/Split 在 C2=4 平面布局下由 DPU-only RDMA 拷贝任务实现：DPU `0x4010=0x48000002`、`0x4024=0x40c0=align4(H*W)*8`、`0x4030/0x4034=W-1/H-1`、`0x403c=(C-1)|((C-1)<<16)`、`0x4050=2`；RDMA `0x5044=0x14041`。RDMA **输入**默认按紧凑 `H*W*8` 字节步进；若输入为 aligned 平面，则设置 `0x504c=(align4(H*W)-H*W)*8`，DPU 输出始终按 `align4(H*W)*8` 步进。已在 5x5 的非对齐平面上验证 aligned 输入的 Concat/Split。每个任务处理一个输入/输出段，当前要求各段通道数为 16 的倍数。
- DPU EW 只原生支持 per-channel 广播（`[C,1,1]`）；厂商对 `[C,1,W]`/`[C,H,1]` 的广播会先插入 identity conv 展开。纯 NPU Softmax 因此需要在 PPU 空间归约、per-channel 布局、MatMul outer-product 或 identity-conv 展开之间选择并实现对应布局。
- 归约路线实测：普通 AveragePool 在厂商 runtime 中走 CPU；GlobalAveragePool 被降为两个 conv 任务而非 PPU。另外尝试按本地 rocket 的 INT8 配方启用 FP16 PPU 平均池化（mode 0x10 + RECIP=65536/k）时输出为全零，改用 mode 0x00 则提交超时，因此当前不公开平均池化；自研 Softmax 的 sum 归约应使用 conv/depthwise/MatMul 等 NPU 路径，PPU 主要用于 MaxPool。
- PPU MaxPool 扩展：已支持 C % 4 == 0（含 C=4）和矩形核（K3x1、K1x3、K4x1、K8x1 等）以及 C=4 的宽度分条（16x100 K8x1 已验证）。实测 kernel/stride 超过 8 在输出高度>1 时会超时，因此当前限制为 kernel、stride ≤ 8；这足以通过链式 K8x1 MaxPool 完成沿 H 的行归约。
- MatMul 布局研究：官方 `B_layout=2` 通过 DPU strided copy（`RDMA_SRC_DMA_CFG` 的 line notch 与负 `RDMA_SURF_NOTCH`）在 NPU 上把 B 打包成 native 块；`B_layout=0` 则看不到硬件 B-normal 模式（runtime 在任务前完成了打包）。这为自研设备侧 transpose/reshape/head 布局转换提供了可行起点。
- 独立 Sigmoid 的 LUT 路径验证了可编程 LUT 表格式：厂商对齐形状使用 DPU/PPU 激活，本库改用 DPU-only LUT 任务输出 FP32 LUT 域中间缓冲，再用一个 RDMA 转换任务缩放为 FP16；对齐输入通过 `0x504c=(align4(P)-P)*8` 的 gap 读取，中间 FP32 缓冲的 gap 为 `(align4(P)-P)*16`。后续 Softmax 的 Exp 表将复用同一骨架。
- FP16 最近邻 2x Upsample 由每个 C2=4 通道组一个 DPU-only RDMA 任务完成：unpooling 配置 `0x5048=0x1249`、RDMA feature mode `0x5044=0xc041`；DPU 的宽度字段写 `2W-1`、高度字段写输入 `H-1`（硬件在 unpooling 中把行数翻倍），`0x4024=2W*8`、`0x4038=(2W)|(2W<<16)`、`0x40c0=32*H*W`。输入需要按 `align4(H*W)` 平面排布；已验证输出与 CPU 逐元素一致。

yolo.cpp 的只读算子审计与缺口清单见 [docs/yolo-operator-audit.md](docs/yolo-operator-audit.md)（不修改 yolo.cpp，后续由用户在 yolo.cpp 项目中引用本库）。

## 尚未实现

1. Tanh 等其他独立激活和独立 BN/LUT 算子；Sigmoid、SiLU、ReLU 已实现。
2. 首层 C=3 紧凑 dense 和 dense 低通道 `C=8`/`N=4` 已实现；剩余 compact C3 的 depthwise 组合，以及 `C ∉ {8,16k}`、`N ∉ {4,8k}` 的通用紧凑尾部。
3. 单条输入行超过 7 个 CBUF bank（`W*C*2 > 7*32768`）时需要按通道切分；当前未实现。N 通道切分也未实现（已验证 N=256 单任务）。另：RK3566 CNA 的稠密卷积要求 `W*(C/16-1) <= 2047`（W 为输入宽度），超过时 CNA 内部 data-entry 计数会溢出并产生错误结果（不是超时）；库内编码器尚未实现 ChannelTile，yolo.cpp 后端在 C=512/W=80 等形状上通过 `split` + 分段卷积 + 部分和 `Add` 规避。
4. 逐元素的标量 Add/Sub/Div、广播 Sub 等变体；同形状 EW、per-channel 广播 Add/Mul/Div/Max 以及标量 `scale` 已实现。
5. 多头 attention 模块、PSABlock residual/FFN 与 C2PSA wrapper 均已按 YOLO11n 尺寸通过合成权重验证；尚未做的是 yolo.cpp 项目中的后端接线与端到端模型验证（按用户要求不修改 yolo.cpp，由用户后续引用本库完成）。
6. depthwise 的 stride/padding 全组合、紧凑通道和其他激活。
7. RK3588 后续优化：attention 已可全 NPU 执行；可继续降低 B 打包/F2N 任务数，并补齐 per-channel 广播 Sub、normal-A 非 32 倍数 K 与 Softmax 非 4 倍数 H。
8. 调用方资源管理、图级生命周期/复用策略和跨设备调度；高层 `Program` 算子与统一 aligned 特征张量的布局管理已实现。动作执行目前仍需调用方创建 Program 并 submit。
9. 稳定的性能测试、错误恢复策略和跨节点管理。

## 构建与测试

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

硬件测试在没有可用 RKNPU 节点时会跳过；具体 FP16 算子测试只会在已实现后端的 RK356x 上运行，其他 SoC 打印原因后 skip。`architecture` 测试不依赖硬件，检查 RK3566/RK3568 与 RK3588 的 profile 数值。当前板上的用户需要对 `/dev/dri/card*` 或 `/dev/dri/renderD*` 的访问权限。测试不依赖任何模型文件或厂商运行时。

开发工具：

- `tools/replay_capture`：用库的设备层重放 `/tmp` 中捕获的厂商任务，验证地址重定位和任务链。需要显式传入抓取目录。
- `tools/reference/`：用本地 RKNN-Toolkit2 合成小型 FP16 参考模型并抓取其命令/BO。仅供逆向，不参与构建和发布。
- `tools/rknpu_top`：类似 `top` 的 RKNPU 监控工具；实时界面以及 `--once`/`--json` 快照。无 root 时利用率显示 `n/a`，进程表只表示谁持有 RKNPU DRM 节点（不是每进程利用率）；详见 [docs/npu-monitor.md](docs/npu-monitor.md)。

## 目录

- [include/rknpu](include/rknpu) — 公共头文件：设备、缓冲、张量、程序、SoC 能力、错误
- [src/arch](src/arch) — SoC profile、架构接口和 RK356x/RK3588 后端
- [src/ops](src/ops) — 与 SoC 无关的算子入口和分发
- [tests](tests) — 类型、设备、架构 profile、MatMul、1x1/3x3 卷积、depthwise、SiLU 融合、tiling/流式、MaxPool、PPU cleanup、Upsample、Concat/Split、Add/Sub/Mul/Div/Max、host 布局/权重打包、Feature↔normal/逻辑转置、QK+Softmax、C2PSA 多头 attention/PSABlock/wrapper、SPPF 完整块、公开 Program API 测试
- [tools](tools) — 重放、合成参考模型与 `rknpu_top` 监控工具
- [docs/architecture.md](docs/architecture.md) — 多 SoC 分层、RK3588 扩展点、多 NPU 设计
- [docs/register-atlas.md](docs/register-atlas.md) — 已确认寄存器、布局和公式
- [docs/library-design.md](docs/library-design.md) — 算子库接口与边界设计
- [docs/environment.md](docs/environment.md) — 之前的板卡、工具和文件记录
- [docs/runtime-reverse.md](docs/runtime-reverse.md) — 厂商 runtime 抓取与重放实验
- [docs/toolkit2-static.md](docs/toolkit2-static.md) — 之前的 Toolkit2 静态逆向记录
- [docs/reference-projects.md](docs/reference-projects.md) — 四个参考项目对比
- [docs/npu-monitor.md](docs/npu-monitor.md) — `rknpu_top` 的指标来源、root 与每进程归因限制、JSON 字段和测试

## 约束与合规

- 不修改、不接入 `yolo.cpp`；本项目独立开发通用算子库。
- 运行时不依赖 RKNN-Toolkit2、`librknnrt.so`、Mesa/Teflon、TFLite 或 PyTorch。
- 不外接 CPU 回退执行算子；不支持的几何/类型在提交前报错。
- 第一版计算精度为 FP16，不做 INT8 量化。不提供通用 FP32 算子/输出或 FP32 测试；FP32 只保留在硬件累加、Conv 静态 bias、LUT 内部中间缓冲以及 host 打包/参考转换边界。
- 多 SoC 支持必须按架构后端隔离；未实机验证的 SoC 编码必须先报 `Unsupported` 或留在 profile 阶段，不能把 RK3566 的位域/布局直接套到 RK3588。多 NPU 调度是独立层，不应写进算子编码器。
- 不下载 RKNN 模型。用户已允许在本机用已有的 RKNN-Toolkit2 合成小型对照模型；这类产物只留在 `/tmp`，不进入仓库、构建或发布。
- 本地厂商二进制、抓取 BO 和工具链代码不复制进库；公开参考项目按各自许可使用（`rk3568-npu` 为 MIT，RK3588 的两个项目为 AGPL，不能直接拷进闭源产品）。

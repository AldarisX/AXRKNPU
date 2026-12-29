# RKNPU 寄存器与命令流证据表

更新日期：2026-12-17。当前验证平台为 RK3566（Orange Pi 3B）、厂商 `rknpu` 驱动 0.9.8（版本字段 `0x38c`）、IOMMU 开启。这里只把有抓取、板端对照或自研命令复跑证据的内容记为已确认；未确认项列在最后。**表中所有具体寄存器值、位域和布局都是 RK3566 的证据，不能直接套用到 RK3588。** 多 SoC 的代码边界见 `docs/architecture.md`。

## 1. 设备与提交

- 独立程序已通过 DRM ioctl 完成内存创建、映射、任务提交和销毁，不链接 `librknnrt.so`。
- 设备节点：厂商 runtime 使用 `/dev/dri/card1`。在一次错误命令之后，同一台板上的 `renderD129` 提交连续超时（驱动打印 soft reset 但未恢复），而新开的 `card1` 仍能正常执行 FP16 MatMul。因此库自动打开节点时优先尝试 `card*`，找不到可用的 rknpu 主节点再回退到 `renderD*`。原因和跨节点恢复语义尚未完全确认。
- 任务描述符为 40 字节。普通单算子/卷积模型的厂商 runtime 使用提交 flags `0x5`（PC + PINGPONG）；带 LUT 的融合 SiLU 图使用 `0x1`（仅 PC）。`core_mask=1`，IOMMU domain 0。本库的 `ProgramState` 记录 job flags，默认 `0x5`，SiLU 融合路径设为 `0x1`。
- 命令字为 `(target << 48) | (value << 16) | reg`。每个任务后跟 4 个 PC tail word；多任务链中前一条 tail 的 `PC_BASE_ADDRESS` 指向下一条命令的地址，`PC_REGISTER_AMOUNTS` 为下一条任务的总 word 数减一（`body_words + 3`，即 RK3566 的 `amount_scale=1`）。PC tail 的目标/字段和 `amount_scale` 由 SoC 后端提供；RK3588 的公开资料给出 `amount_scale=2`，尚未实机验证。
- 已用独立重放工具读取 MobileNetV1 的 53 个厂商任务，将 CNA `0x1070/0x1110`、DPU `0x4020`、DPU_RDMA `0x5018/0x5020` 和 PC tail `0x0010` 的旧地址替换为新 BO 地址后重新提交。输出 BO 与厂商捕获的 post 内容逐字节一致。
- 自研 `Program` 已能提交单任务和双任务链；同一 PC-chain 上两个 FP16 MatMul 都得到正确结果。
- 库当前使用驱动 flags=0 的非缓存映射，CPU 写完直接提交即可。厂商 runtime 则使用带 cacheable 标志的 BO（观察到 flags=0x403 或 0x40b）并调用 `MEM_SYNC`。对非缓存 BO 调用 `MEM_SYNC`（flags 1/2）会返回 EINVAL；如果以后为了性能改用 cacheable 分配，必须同时实现提交前/后的 sync。
- 一次 `submit` 失败或超时后，当前 `Device`/`Program` 会把该设备上下文标记为失败，后续提交在发起 ioctl 之前直接报错，要求重新打开 Device，避免重复挂起任务。仅调用 `RKNPU_ACT_RESET` 并不保证能从所有失败状态恢复。
- 设备 BO 在驱动复用物理页时不一定被清零，而 CNA/DPU 会读取行/原子填充区域。一次只写有效数据、未初始化尾部导致任务超时；在 `Device::allocate` 中统一清零后，同样的命令和缓冲大小立即正常。因此库内所有设备分配都在建立映射后清零，调用方不应依赖未写入的填充字节。

重放工具位于 `tools/replay_capture.cpp`，只用于开发验证。抓取到的厂商数据不进入仓库或发布产物。

## 2. 精度编码与 FP16 MatMul

### 2.1 精度字段（RK3566）

RK3566 与 RK3588 的 CNA/CMAC/ACCU 字段位置不同；以下值由本机捕获和 FP16 卷积/MatMul 实测确认：

| 位置 | 字段 | FP16 路径取值 |
|---|---|---:|
| CNA `CONV_CON1 0x100c` | `IN_PRECISION` bits 5:4 / `PROC_PRECISION` bits 9:8 | 2 / 2，合计 `0x220` |
| CMAC `MISC_CTRL 0x200c` | `PROC_PRECISION` bits 13:12 | 2，另加 `QD_EN=1`，合计 `0x2001` |
| ACCU `MISC_CFG 0x300c` | `PROC_PRECISION` bits 9:8 | 2，合计 `0x2000` |
| DPU `DATA_FORMAT 0x4010` | `OUT_PRECISION` bits 29:31 / `IN_PRECISION` bits 26:28 / `PROC_PRECISION` bits 1:0 | FP16 入、FP16 出为 2 / 2 / 2，即 `0x48000002`；FP16 入、FP32 出为 5 / 2 / 2，即 `0xa8000002` |

对照的 INT8→INT32 MatMul 任务使用 CNA `0x100c=0`、CMAC `0x200c=1`、ACCU `0x300c=0`、DPU `0x4010=0x80000000`（int32 输出码 4）。

### 2.2 MatMul FP16 特征输出路径（库当前实现）

本库不提供通用 FP32 算子、FP32 MatMul 输出路径或 FP32 测试；以下只描述公开/内部 FP16 MatMul（`Program::matmul_normal_a` / `matmul_native_a`）。

- A 支持两种 FP16 布局：normal `[M,K]` 行优先（`matmul_normal_a`），或 native-A Feature `[C=K,H=M,W=1]`（`matmul_native_a`，物理 `[K/4][align4(M)][4]`）；B 为 native `[N/8][K/16][N0=8][K0=16]`。
- 结果**只写 FP16 Feature** `[C=N,H=M,W=1]`（`[N/4][align4(M)][4]`，保存 `(A*B)^T`）。DPU 关键字段：`DATA_FORMAT=0x48000002`、`DST_SURF_STRIDE=8*align4(M)`、`SURFACE_ADD=16*align4(M)`、`notch=0`；CORE 坐标仍为 `W=1,H=M`。
- A-native 的 CNA 几何是 `data_w=M,data_h=1`，`0x1010=min(data_h,18)<<4`（即 grains=1），`0x1028=data_w`、`0x102c=data_w*data_h`、`0x1044=(data_w<<16)|(data_w*K/16)`、`0x107c=0x1080=M`、`0x1084=(M<<16)|1`、`0x1088=K`；normal A 使用 `data_w=1,data_h=M`、line stride `K/4`、surface stride 1。
- 权重 B 原生布局：

```
offset(n, k) = (n / 8) * (K / 16) * 8 * 16
             + (k / 16) * 8 * 16
             + (n % 8) * 16
             + (k % 16)
```

- 已验证（FP16 输出与 FP16 舍入操作数的 CPU 参考）：normal/native A 的 `4x64x32`、`8x64x32`、`16x128x64`、`4x32x16`、`6x32x16`（M 非4倍数）、`64x256x128`、`400x32x400`，以及同一 Program 双任务链；最大误差 0。`M=1` 报 `Unsupported`。
- 单数据 bank 时 A 输入上限约 32KiB（M=40,K=400 通过，M=41 起错误）。编码器现在按 B 权重占用在 8 个 CBUF bank 之间分配 A 的数据 bank：normal A 最多 7 个（每 tile 最多 2047 行且受 bank 容量约束），A-native 保守限制为 2 个数据 bank；每个 tile 写临时 C-feature 后用 DPU 行拷贝拼回完整输出。已验证 41x400x64、400x400x64、400x400x400；M 上限提高到 16384。MatMul B native 布局与 1x1 dense 卷积权重布局相同，1x1 卷积可直接使用 MatMul B 打包结果。输出逻辑形状仍为 `[N][M][1]`，但 DPU 写入时把 M 维作为宽 W：单 tile 路径用 `W=M,H=1`，分块路径在所有保持最小 tile 数的方案中选择最大的 M 因数作为 `out_w`（`out_w≤min(2047,max_tile_rows)`），每块仍写临时 Feature 再按宽行拷贝拼回。`m=1024,k=16,n=16` 从约 0.22 ms 降到约 0.09 ms，`m=1024,k=16,n=256` 从约 1.24 ms 降到约 0.22 ms；400×400 transpose 的 grouped MatMul 从约 2.8 ms 降到约 0.8 ms。
- 厂商 MatMul API 另有 FP16→FP32 输出和 AC_layout=1 native 模式；本库不提供这些模式。早期 C-normal FP32/C-native/C-normal FP16 实验均未进入正式 API，相关代码和测试已移除。C-feature FP16 输出是目前唯一使用的 MatMul 结果布局。

### 2.3 Feature↔normal 布局转换、逻辑 Feature 转置与 attention（已实现）

- `Program::feature_to_normal`：Feature `[C][H][W]`（按 `t=h*W+w` 展平）→ 连续 FP16 normal `[T][C]`，`normal[t,c]=feature[c,h,w]`。每个 token 一个 DPU 任务：RDMA 输入 `W=1,H=1,C=C`，surface notch `(align4(T)-1)*8`；DPU 输出 `W=C/4,H=1,C=4`，输出 plane stride `C*2`；需要 `C%16==0`。
- `Program::normal_to_feature`：normal `[T][C]` → Feature `[C][H][W]`，每4通道组一个任务（line notch `((C-4)/4)<<19`，输出 `W=1,H=T,C=4`）；需要 `C%16==0`，T≤8192。
- `Program::transpose_feature`：Feature 逻辑转置 `[C][H][W]→[T][C][1]`。要求 C%4==0、T%4==0、2≤blocks≤16384（blocks=(C/4)*(T/4)）。实现为 4×4 块转置：把连续 4 个块合并成 64 值 super-row，用 64×64 块对角置换 MatMul（A 使用最多 7 个数据 bank）一次转置多个块，再用 T/4 个 DPU strided copy 写回 `[T][C]` Feature；`T/4` 不能被 4 整除时退回 16×16 块 MatMul + 分块 scatter。已验证 16x16、4x4x2、32x8x2、64x64、64x400、400x400 全部逐元素一致；400×400 当前约 1.8 ms（宽输出 MatMul 改造后，scatter 仍约 1.0 ms）。
- `Program::softmax` 的可选 `scale` 折叠进 Exp 前的 `scale/2` 广播向量，计算 `softmax(scale*input)`；max 取负后用一次广播 Add 完成减 max，行 sum 直接用广播 Div 写输出，省去两个全张量缓冲/整张量 pass。
- 完整单 head attention：`feature_to_normal(Q)`→打包 B(q)→`matmul_native_a(K,q)` 分数→`softmax`→`transpose_feature(P)`、`transpose_feature(V)`→`feature_to_normal(V_T)` 得 v normal→打包 B=v^T→`matmul_native_a(P_T,vT)` 得到 `C=hd,H=queries` 输出。T=64/400、dim=32、hd=64 通过：概率误差约 `7.4e-5`/`1.2e-5`，输出误差约 `7.4e-5`/`1.7e-5`。
- 新增 `Device::reshape_feature`（C 与 H*W 不变的零拷贝 Feature 视图）、`Device::create_feature_view(buffer, shape, offset)`（在已有 Buffer 的 16 字节对齐偏移处创建零拷贝 Feature 视图，用于图级 concat/split 别名）和 `Program::scale`（每通道广播 Mul 的标量乘法，C%16）；`test_attention_block` 已按 yolo11n 尺寸（C=128,nh=2,kd=32,hd=64,T=400）验证完整多头 attention 模块：qkv Conv+bias+SiLU→split/reshape→每 head QK/scale/Softmax/转置/PV→concat→pe depthwise+bias+SiLU→Add→proj Conv+bias+SiLU，各阶段与 CPU 0 mismatch（qkv 4.2e-4、head 9.1e-5、pe/proj 3.2e-4、Add 0）。
- PSABlock residual/FFN 与 C2PSA wrapper 已在 `test_attention_block` 中与 CPU 分阶段对齐（Add 0 mismatch，FFN/cv1/cv2 误差约 3.5e-4）；SPPF 完整块（大 C MaxPool+concat+conv）在 `test_sppf_block` 中验证（最大误差约 3.5e-4），MaxPool/Upsample 大形状全部 0 mismatch（ctest 27/27）。yolo.cpp 后端已接入端到端模型；`Program::scale` 当前只支持标量 Mul。

## 3. 稠密空间 FP16 卷积

为补齐空间卷积，使用了本地已有的 RKNN-Toolkit2 2.5.0（不需要下载任何模型），在本地生成只有单层 Conv 的合成 ONNX 模型并以 `do_quantization=False` 编译到 `rk3568` 目标，再通过厂商 runtime 抓取第一个 submit 的 BO。用户已明确允许用本地合成小模型做逆向对照；模型和工具链产物不进入仓库，也不进入算子库运行路径。

### 3.1 数据布局

对 `H=5, W=5, C=16, N=8, K=3` 等模型从抓取 BO 反解并与 CPU 结果对照，确认：

- 输入特征（FP16）：`[C/4][H][W][4]`，即 4 通道平面块，像素按行优先，`C2=4`。输入 BO 256/256、400/400、512/512 个元素与捕获布局一致。CNA 输入 surface stride 寄存器 `0x1080` 决定通道组步进；设成 `align4(H*W)` 时可直接读取 aligned 平面，见 3.7。
- 权重（FP16）：`[N/8][C/16][tap (ky,kx 行优先)][N0=8][C0=16]`。C=32/N=16/K=3 的抓取中，tap 维度位于 C 组之内、N0/C0 之前；`[N][C][tap]` 不是正确顺序。当前自研编码要求 `C` 为 16 的倍数、`N` 为 8 的倍数并使用完整分组。
- 输出（FP16）：`[N/4][align4(Hout*Wout)][4]`，`C2=4`。每个 4 通道平面按 4 个像素对齐；例如 3x3 输出每个平面占 `align4(9)*4 = 48` 个 FP16，而不是紧凑的 36 个。读回时不能用 dense 布局。
- 输入/权重布局和输出布局在厂商 BO 与自研命令之间做过逐字对照：把捕获的输入、权重 BO 喂给自研命令，得到的 4096 字节输出与厂商任务完全一致。

### 3.2 已确认的寄存器公式

下面的寄存器集合已在 `H=5,W=5,C=16,N=8,3x3,s=1,p=0` 上与厂商捕获非地址寄存器逐项相等，并在多个自研模型中跑通。

CNA：

- `CONV_CON1=0x220`，`CONV_CON2=grains<<4`，`CONV_CON3=(stride<<3)|stride`，`CONV_CON4=0`。
- `DATA_SIZE0=(W<<16)|H`，`DATA_SIZE1=((C-1)<<16)|C`，`DATA_SIZE2=Wout`，`DATA_SIZE3=Wout*Hout`。
- `WEIGHT_SIZE0=N*C*K*K*2`，`WEIGHT_SIZE1=C*K*K*2`，`WEIGHT_SIZE2=(K<<24)|(K<<16)|N`。
- `CBUF_CON0=(weight_banks<<4)|data_banks`。在单任务范围内，`data_banks=max(1, ceil(H*W*C*2 / 32768))`，`weight_banks=8-data_banks`；若权重不装下剩余 bank，就需要 tiling/streaming。观察到的 `0x71`、`0x62`、`0x44` 分别对应 (weight,data)=(7,1)、(6,2)、(4,4)。
- `CBUF_CON1=(W<<16)|(W*C/16)`，`DMA_CON0=0x00171c07`，`DMA_CON1=W`，`DMA_CON2=W*H`，`FC_DATA_SIZE0=(W<<16)|H`，`FC_DATA_SIZE1=C`。
- `CVT_CON0=0xa`，`CVT_CON1..4=0x00010000`；`PAD_CON0=(pad_left<<4)|pad_top`（对 1 像素四周 pad 捕获为 `0x11`，输入数据仍按原 `W,H` 读，CNA 负责边缘零填充）。
- `FEATURE_GRAINS` 规则（RK3566 FP16 稠密卷积，实测拟合，输出宽度 `Wout>=2`）：

```
grains = min(H, stride_y + kernel_height + stride_y * floor(16 / Wout))
```

  这解释了 1x1/3x3、stride 1/2、H=4..64、W=2..48 的抓取值；例如 3x3 s=1、5x5 输入（Wout=3）得到 5，3x3 s=2、pad=1、7x7 输入（Wout=4）得到 7。`Wout=1` 观察到特殊行为（一个 1x20x1 卷积为 1，而厂商 MatMul 宽度为 1 时遵循 `min(M,18)`），当前实现直接拒绝 `Wout<2`，后续单独处理。

CMAC/ACCU：

- `0x200c=0x2001`，`0x300c=0x2000`。
- `ACCU 0x3010=((Hout-1)<<16)|(Wout-1)`，`0x3014=N-1`，`0x302c=0`。

DPU（FP16 输出，C2=4 平面）：

- `0x4010=0x48000002`，`0x4014=0`，`0x4024=8*align4(Hout*Wout)`，`0x40c0=16*align4(Hout*Wout)`，`0x4038=0`。
- `0x4030=Wout-1`，`0x4034=Hout-1`，`0x403c=((N-1)<<16)|(N-1)`。
- 还写入 DPU 初始化常量：无 bias 时 `0x4040=0x53`，有 bias 时为 `0x158`（见 3.4）；`0x4060=0x53`、`0x4050=0x126`、`0x4070=0x383`、`0x4078=1`、`0x4084=1` 等，详见 `src/arch/rk356x/conv.cpp`。

任务：

- 稠密卷积可以只启用 `enable_mask=0xf`（CNA/CMAC/ACCU/DPU）、`op_enable=0xf`、`int_mask=0x300`；不需要 DPU_RDMA，也不需要额外的量化系数流。
- 1x1 和 3x3 均通过自研命令复跑：3x3 s=1、5x5、C=16、N=8 输出 72 个元素全对，最大误差约 `6.0e-5`；3x3 s=2、pad=1、7x7 输出 128 个元素全对，最大误差约 `5.4e-5`。

### 3.3 Depthwise 卷积

对 `groups=Cin=Cout` 的 depthwise 模型抓取并复现了 `C=16`、`C=32`、`3x3,s=1,p=0` 的路径：

- 输入和输出布局与稠密卷积相同（输入 `C2=4` 平面，输出 `C2=4` 且平面按 4 像素对齐）。
- 权重 FP16 布局是 `[C/16][tap][C0=16]`（tap 行优先）。C=32 时位置 0..143 是通道组 0 的 9 个 tap，位置 144 起是通道组 1；不是稠密卷积的 `[N/8][C/16][tap][N0][C0]`。
- 与稠密卷积不同的寄存器：CNA `CONV_CON1=0x223`（`CONV_MODE=3`），CMAC `0x200c=0x2003`（加 `DW_EN`），ACCU `0x300c=0x2002`，DPU `FEATURE_MODE_CFG=0x138`（`CONV_MODE=3`），DPU `BS_OW_CFG=0x36e`，DPU `SURFACE_ADD=32*align4(Hout*Wout)`（为稠密卷积的两倍）。
- depthwise 的 `WEIGHT_SIZE0` 和 `WEIGHT_SIZE1` 都是 `C*K*K*2`，`WEIGHT_SIZE2` 的 kernel 数为 1。`FEATURE_GRAINS` 在抓取范围内使用与稠密卷积相同的公式。
- 库内自研命令验证了 `3x3,s=1,p=0` 的 C=16 和 C=32 两种情形；144/144 和 288/288 个输出全部与 CPU 参考一致。

当前同样只要求 `C` 为 16 的倍数、单任务；bias 和 SiLU 已支持。更宽的深度卷积和大于 7 个 CBUF bank 的特征需要后续 tiling。

### 3.4 Bias 路径

对稠密和 depthwise 模型生成了带 bias 的合成 FP16 参考并捕获。已确认的路径：

- bias 是输出通道数的 **FP32** 值（每通道一个），在加法器阶段加入，之后再转换为 FP16 输出；输入/权重布局和卷积主路径不变。
- 任务额外启用 DPU_RDMA：`enable_mask=op_enable=0x1f`，DPU `BS_CFG 0x4040=0x158`（无 bias 是 `0x53`）。DPU_RDMA 先写 `0x5004=0xe`。
- DPU_RDMA 配置（`target=0x2001`）：`0x500c=Wout-1`、`0x5010=Hout-1`、`0x5014=N-1`、`0x5018=0`、`0x501c=2`、`0x5020=BS_BASE_ADDR`、`0x5024=N/2-1`、`0x5028=1`、`0x502c=0`、`0x5030=0`、`0x5034=1`、`0x5038=0`、`0x503c=0`、`0x5040=0`、`0x5044=0x2c040`（稠密）/`0x2c046`（depthwise）、`0x5048=0`、`0x504c=0`、`0x5064=0`、`0x5068=0x1010101`。
- 厂商把 bias 紧跟在权重 BO 后（按 64 字节对齐）；DPU_RDMA 只要求一个有效的 BS 地址。本库使用独立的 bias 缓冲，自研命令同样正确。
- `N=8/16/32` 的稠密模型和 `C=16/32` 的 depthwise 模型给出了相同的字段规律；自研命令在稠密 `3x3,N=16`、depthwise `3x3,C=16/C=32` 上全部输出与 CPU 参考一致。误差主要来自 FP16 输出在较大 bias 附近的舍入。

### 3.5 SiLU 与 bias+SiLU 融合路径

用本地 Toolkit2 生成了 Conv+SiLU、Conv+bias+SiLU、depthwise+SiLU、depthwise+bias+SiLU 的 FP16 参考并抓取。已验证的融合路径是：

- 每个 SiLU 卷积先发两个 **LUT loader** 任务，再发一个带 LUT/BN/EW 配置的卷积任务，最后发一个 DPU-only 的 FP32→FP16 转换任务。
- LUT loader 任务：`enable_mask=op_enable=0x18`，`op_idx=1`，`int_mask=0x300`；body 584 word = 69 个 DPU/DPU_RDMA 配置 word + `0x4100` 访问配置（LE 表 `0x20000`、LO 表 `0x30000`）+ 514 个 `0x4104` 数据 word。LE/LO 表固定，完整数据在 `src/arch/rk356x/silu_lut.hpp`。loader 的 DPU 源/目标字段 `0x4020`、`0x5018` 在厂商流中指向命令起始；本库指向卷积的 FP32 临时缓冲，数值验证通过。
- 卷积+SiLU 任务：`enable_mask/op_enable=0x0f`（无 bias）或 `0x1f`（有 bias）。所有启用的 S_POINTER 写 `0x30`（CNA/CMAC/CORE/DPU，带 bias 时还有 DPU_RDMA）；`bias`-only 路径仍使用 `0x0e`。DPU 输出先写 FP32 临时缓冲：`DATA_FORMAT=0xa8000002`，`DST_SURF_STRIDE=16*align4(P)`，`SURFACE_ADD=32*align4(P)`（depthwise 为 `64*align4(P)`）。BN/EW/LUT 关键值：`0x4060=0x48`、`0x4064=0x80000000`、`0x4068=0x69840000`、`0x4070=0x302`、`0x4108=0x68`、`0x410c=0x50500`、`0x4110=0xffffc000`、`0x411c=0x4000`、`0x4128=0x40320000`、`0x412c=0x1a0`；其余 0x4100..0x412c 为 0。带 bias 时 `BS_CFG=0x158`，DPU_RDMA feature mode `0x5044` 为 `0x14040`（dense）/`0x14046`（depthwise）；不带 SiLU 的 bias-only 路径是 `0x2c040`/`0x2c046`。
- 最后的 DPU-only 转换任务：`enable_mask=op_enable=0x18`，`DATA_FORMAT=0x54000002`（FP32 入、FP16 出），读取上一任务的 FP32 临时缓冲（DPU_RDMA `0x5018`/`0x5038`）并写到最终 FP16 输出（DPU `0x4020`）。常量 `0x4040=0x4060=0x42`、`0x4048=0x4068=0x22cd0000`、`0x4070=0x383`、DPU_RDMA `0x5044=0x2c041`；`0x4024=0x40c0=8*align4(P)`；`0x504c=(align4(P)-P)*16`（P=25 时为 `0x30`，P=30 时为 `0x20`，P=9216 时为 0）。无 bias 的厂商转换任务是 59 word 的短 DPU_RDMA 配置；bias+SiLU 使用 69 word 的完整配置（额外写 `0x501c/0x5024/0x5028/0x5030/0x5034/0x503c/0x5040/0x5048/0x5064/0x5068`）。本库按是否有 bias 复现这两种形式。
- 残差 Add 融合（`Program::conv2d_add`）：SiLU 路径在最后的转换任务中启用 EW RDMA：`EW_CFG 0x4070=0x100002d0`，`ERDMA_CFG 0x5034=0x40000004`，`EW_BASE_ADDR 0x5038=残差地址`，`0x503c=EW surface stride-8`、`0x5040=EW surface stride`。RK3566 的残差读取与 FP32 中间读取共用 `0x504c` surface notch；仅当 `align4(Hout*Wout)==Hout*Wout`（`H*W` 为 4 的倍数）时 FP32 与 FP16 两个平面 gap 都为 0，因此 SiLU 残差融合限制在 `H*W%4==0` 并已验证 160×160 分 band 形状。无 SiLU 路径在卷积 band 任务的 DPU EW 阶段读取残差（同样 `EW_CFG=0x100002d0`、`ERDMA_CFG=0x40000004`、`0x5038/0x503c/0x5040`），并把 `0x504c` 设为 residual band 的 surface notch；已验证非对齐 5×5 与 64×64 分 band 形状。C=8 输入的 pad-in wrapper 会把 residual 传入内层卷积；N=4 的 pad-out wrapper 拒绝 residual。depthwise 残差融合不支持（实验结果为错误/超时），公开 API 会报 `Unsupported`。
- 提交必须使用 **PC-only job flags `0x1`**；S_POINTER 也必须和融合任务一致为 `0x30`。实测用 `0x5` 或 S_POINTER `0x0e` 时任务能完成但 SiLU 结果错误。20 次独立进程、140 次融合提交在 RK3566 上全部通过。
- 自研命令已验证：dense `C=16/32`、`N=8/16/32`、`K=1/3`、stride=1、pad=0/1，depthwise `C=16/32`、`K=3`、stride=1、pad=1，均可选 FP32 bias；与 CPU FP32 参考相比最大绝对误差约 `1e-5` 到 `6e-4`（主要是最终 FP16 输出舍入）。
- SiLU 已实现为卷积/深度卷积的融合属性（`Conv2dJob::activation`），并新增独立 `Program::silu`（Sigmoid LUT + EW Mul）和 `Program::relu`（Sub 零缓冲 + EW Max）组合；固定 LUT 的域来自厂商 FP16 参考，尚未系统测试超出该域的大输入/饱和行为。
- **缩放 SiLU（`Conv2dAttrs::silu_scaled` / `silu_scaled_keep`）**：为把融合 SiLU 的中间缓冲从 FP32 降到 FP16，调用方先按 `kSiluScaledWeightScale = 1/22.13043` 预缩放卷积权重和 bias，使 LUT 输入落在 `u=x/22.13`；编码器加载 `src/arch/rk356x/silu_lut_scaled.hpp`（沿用原 SiLU LUT 节点映射 LE `u=-5.8+0.011328*i`、LO `u=0+0.011328*i`，表值为 `256*SiLU(22.13*u)`），DPU 直接写 FP16 中间缓冲（`0x48000002`/`8` 字节 stride）。默认路径追加一个每通道广播 Mul 任务，把中间值乘 `kSiluScaledRestore = 1/256`（half `0x1c00`）写成最终 FP16 输出；`silu_scaled_keep=true` 时跳过 Mul，输出保持约 256 倍，要求消费者把 `kSiluScaledRestore` 乘进输入权重。选 F≈22.13 是为了让恢复倍率成为精确的 2 的幂（权重和激活缩放无额外尾数舍入），同时让正区间硬件线性延伸段斜率与表内一致；实测高值延伸段斜率约 0.9998。FP16 中间值可表示 SiLU 幅值到约 256，表节点覆盖 x≈±128；测试图像实际 SiLU 峰值约 110。精度：`test_silu_scaled` 中 dense/depthwise/C8/compact 最大绝对误差约 6.8e-3，高幅值（到 150）约 0.25，两段卷积 keep 链约 2.0e-3；yolo 后端只在输出仅被单个后续卷积消费的层使用 keep 模式，恢复倍率折进消费者权重，避免额外的广播 Mul 和一次 FP16 舍入。该路径要求 `silu=true`、无 residual Add、`N%16==0`、`N/H/W<=8192`；`Program::conv2d_add` 的 residual 融合仍走原 FP32 中间路径。

### 3.6 空间 tiling 与权重流式加载

用更大的 FP16 合成卷积抓取并验证了多 band 和权重超过 CBUF 的情况：

- RK3566 的 8 个 CBUF bank 每 bank 32 KB。CNA 的 **weight banks 是流式缓冲**，不要求完整权重驻留。`C=128,N=128,K=3` 的权重为 294912 B，超过 7 个 bank，厂商仍用 1 个任务、`data_banks=1, weight_banks=7` 执行；旧的“权重必须装下剩余 bank”限制因此已被移除。
- 观察到的 bank 分配：完整 feature 不超过 7 个 bank 时 `data_banks=max(1,ceil(feature_bytes/32768))`、`weight_banks=8-data_banks`（例如 8x8xC128 的 16 KB feature 得到 data1/weight7）；完整 feature 超过 7 个 bank 时使用 `data_banks=7, weight_banks=1`，再把输入高度切成 band。每 band 必须满足 `Hin*W*C*2 <= data_banks*32768`。
- 权重流式加载的约束：硬件按输出通道组读取权重，dense 的 8 通道组权重块为 `8*C*K*K*2` 字节（depthwise 为 `16*K*K*2`）。该块必须能放进 weight banks；否则编码器会减少 data banks 以预留足够 weight banks，并把 feature 多切一个 band。实测 C=256/K=3 的 8 通道块为 36864 B（至少 2 个 weight bank），C=512/K=3 为 73728 B（至少 3 个 weight bank）；此前 7/1 或 6/2 分配会让 CNA 权重流式读取越界并导致任务超时。
- 厂商 `H=96,W=96,C=16,N=8,K=3,s=1,p=1` 被切成两个输出 band：band0 73 行（输入 74 行）、band1 23 行（输入 24 行）；`H=32,W=32,C=128,N=128,K=3,s=1,p=1` 切成输出 band 27+5 行。切法与“尽量装满当前 data banks，再处理剩余输出行”的贪心结果一致。
- 每个 band 任务中随 band 变化的字段：CNA `0x1020`/`0x1084` 的 `Hin`、`0x102c=Wout*Hout_band`、`0x1040` 的 `WEIGHT_REUSE` 位、`0x1068` 的 `pad_top`、`0x1070` 输入地址、`0x3010` 的 H 维、DPU `0x4034`/输出地址，以及带 bias 时 DPU_RDMA `0x5010=Hout_band-1`。保持全尺寸的字段包括 `0x107c=W`、`0x1080=W*H_full`、CNA/DPU 的宽度和通道数、`0x4024`/`0x40c0` 的全输出版面 stride/surface-add。
- 输入 band 地址偏移为 `in_start * W * 4 * 2` 字节；输出 band 偏移为 `out_start * Wout * 4 * 2` 字节（最终 FP16）或 `*4`（SiLU 的 FP32 中间缓冲）。DPU 输出 stride/surface-add 始终按完整 `Hout*Wout` 版面，而不是 band 版面。
- `CNA_CBUF_CON0` 的 bit13 是 `WEIGHT_REUSE`。后续 band 只在 `weight_bytes <= weight_banks*32768` 时设置它（权重完整驻留 buffer 才复用）；权重大于 weight banks 时厂商不设该位并重新流式读取。实测：`H96W96C16N8`（2304 B）和 `H64W64C32N8`（4608 B）设置，`H32W32C128N128`（294912 B）不设置。
- 融合 SiLU 的 tiling：两个 LUT loader 只在最前面发一次，然后所有 conv+SiLU band 任务写同一个全尺寸 FP32 中间缓冲，最后只发一个全尺寸 DPU 转换任务。`H96W96C16N8` 的厂商流被复现，最终输出与厂商 BO 逐字节一致。
- 实测 `N=256`、`C=128,K=3` 的权重流式任务可单任务执行；当前范围内没有做 N 通道切分。按 N/C 的通道切分仍需留给单行超过 7 个 bank 的情况。
- CNA 稠密卷积还有通道×宽度的硬件上限：`W*(C/16 - 1) <= 2047`（等价于 `W*C/16 <= 2048 + W - 1`）。超过时任务仍能提交但结果错误（不是超时）；已用独立小形状确认边界（C=512 时 W=66 正确、W=67 错误；C=448 时 75/76；C=1024 时 32/33；C=64 时 682/683）。厂商 runtime 对此使用 ChannelTile；本库编码器尚未实现该切分，调用方需要用 split + 分段卷积 + 部分和 Add（并只加一次 bias、融合 SiLU 放在求和后）规避。
- 自研测试覆盖 8 个 tiling/流式形状（含 N=256、权重超过 7 banks、空间 band、空间+流式组合、banded SiLU、banded bias+SiLU、depthwise banded SiLU+bias、N=128 权重流式+SiLU），全部与 CPU 参考一致。另与大空间、大权重、空间+权重流式、无 bias 大 SiLU 的厂商输出做逐半精度比较，均为 0 差异。

### 3.7 当前边界

当前 RK356x 的 `encode_fp16_conv2d` / depthwise 路径支持按输入行切 band 的多任务链和权重流式加载；仍限制 `kernel<=7`、`C` 为 16 的倍数、`N` 为 8 的倍数、方形核、dilation=1、可选 FP32 bias、可选 SiLU 激活。以下能力尚未实现或尚未验证：

1. `C` 不是 16 的倍数时的紧凑通道尾部；厂商在 C=4/8/12/24 时会压紧权重，当前实现要求调用方或上层补齐到 16，只实现完整分组。
2. C=3 首层的 ARGB/特殊输入路径；可以用补零到 16 通道的通用平面路径替代，但尚未自研验证。
3. 其他激活（ReLU/Tanh 等）、独立 BN/LUT 算子；不实现 FP32 输出或通用 FP32 算子。当前已有 SiLU 融合和独立 Sigmoid/Exp LUT。
4. 单条输入行超过 7 个 CBUF bank（`W*C*2 > 7*32768`）时无法只靠空间 band 解决，需要输入/权重通道切分；YOLO 常见层单行约 `W*C*2 ≈ 20480` B，不会触发。N 通道切分也未实现（已验证 N=256 单任务）。
5. `Wout=1` 和输出宽度较小时的特殊 `FEATURE_GRAINS`/布局规则。
6. depthwise 的 `C` 不是 16 的倍数、其他激活和所有 stride/padding 组合的完整覆盖（SiLU 已覆盖 `3x3,s=1,p=0/p=1` 的部分组合）。
7. 主机侧物理布局转换（NCHW/FP32 与内部 `[C/4][H][W][4]` 之间）以及公开算子 API。当前内部编码器只接受已经打包好的设备和权重缓冲。
8. RK3588 的其余寄存器编码和多 NPU 任务调度；当前已有 C2=8 host 布局和单核 FP16 MatMul 编码器（离线寄存器对照、待实机验证），其余路径仍未实现。详见 [rk3588-port.md](rk3588-port.md)。

### 3.7 Aligned 输入与当前 tiling 边界

- 输入可以是 compact（`H*W`）或 aligned（`align4(H*W)`）平面；aligned 输入把 CNA `0x1080` 设为 `align4(H*W)`，行 stride 仍为 `W`。dense 和 depthwise 的 H=5/W=5、H=7/W=7 aligned 用例均与 CPU 一致。
- 空间 band tiling 并不要求特征平面是 4 的倍数：H=65、W=65、C=32、N=8 已在 compact 和 aligned 输入下与 CPU 一致。此前该形状出现约 0.52 的误差，后确认是 `test_fp16_conv3x3` 的 CPU 参考使用了未舍入的 FP32 输入（大特征图的输入值超出 FP16 精确表示范围），而硬件使用 FP16 舍入后的值；把参考改为 FP16 舍入值后误差消失。这个用例提醒：大形状测试的参考必须从实际喂给 NPU 的 FP16 数据计算。

## 4. FP16 MaxPool（PPU 路径）

RK3566 的 FP16 MaxPool 走 PPU/PPU_RDMA 单元。用厂商 FP16 MaxPool 模型抓取并结合板端 CPU 参考验证了以下规则。

### 4.1 任务与寄存器

- 任务使用 PPU target `0x4001` 和 PPU_RDMA target `0x8001`，`enable_mask=op_enable=0x60`，`int_mask=0xc00`，任务 body 29 word。
- 输入/输出沿用 C2=4 平面布局：输入每个通道组平面按 `align4(H*W)` 个像素排布，行 stride 为 `W*8` 字节，平面 stride 为 `align4(H*W)*8` 字节；输出平面 stride 为 `align4(Hout*Wout)*8` 字节，和卷积 DPU 输出布局一致。
- PPU 寄存器：
  - PPU：`0x6004=0xe`；`0x600c/0x6010/0x6014` 为输入 cube 的 W/H/C 减 1；`0x6018/0x601c/0x6020` 为输出 cube 的 W/H/C 减 1；`0x6024` 是 operation mode；`0x6034` 为 kernel/stride 配置；`0x6038/0x603c` 在 MaxPool 中为 0；`0x6040` 为 padding 配置；`0x6044..0x6050` 为 padding value；`0x6070` 为输出地址；`0x607c` 为输出平面 stride；`0x6084` 为 DATA_FORMAT；`0x60dc=3`。
  - PPU_RDMA：`0x7004=0xe`；`0x700c/0x7010/0x7014` 为输入 cube 的 W/H/C 减 1；`0x7018=1`；`0x701c` 为输入地址；`0x7024` 为输入行 stride（完整 `W*8`）；`0x7028` 为输入平面 stride；`0x7030=2`（输入 FP16）。
- `0x6024` 的 MaxPool 基值为 `0x11`（max 方法 + flying）；水平分带时额外设置 `NOTCH_ADDR` 字段（bits 16..28）为 `full_wout - strip_width`。
- `0x6034`：`(kernel_stride_height-1)<<20 | (kernel_stride_width-1)<<16 | (kernel_height-1)<<8 | (kernel_width-1)`。当前仅实现方形 3x3 和 5x5 核。
- `0x6040`：`[3:0] left, [7:4] top, [11:8] right, [15:12] bottom`。top/left 使用请求的 padding；bottom/right 取使所有输出窗口落在输入+padding 内的有效值。水平条带按条带重新计算 left/right。
- MaxPool 的 FP16 padding value 为 `0xfbff`（四个寄存器均写入该值），对有限输入等价于 `-inf`。
- 输出 `DATA_FORMAT` 为 `((dst_surf_stride/16)<<4) | 2`；例如输出平面 stride `0x200` 对应 `0x202`，`0xe0` 对应 `0xe2`。

### 4.2 宽度限制与水平分带

板端单任务探测和厂商抓取共同确认的 RK3566 PPU 限制：

- 单个 PPU 任务的输入条带宽度最多 **32** 列；
- 3x3 MaxPool 的输出条带宽度最多 **32** 列；
- 5x5 MaxPool 的输出条带宽度最多 **16** 列。

因此宽池化会拆成水平条带。对每个条带：输入/输出指针分别按 `in_start*8`、`out_start*8` 偏移；`NOTCH_ADDR = full_wout - strip_width`；top/bottom 仍按完整图像计算；left/right 按当前条带计算。条带宽度采用与厂商一致的平衡分法（余数放在最后），例如 `W=33` 分为 `16+17`，`W=200` 分为 `28×3+29×4`，K5 的 `W=64` 分为 `16×4`。

已验证的厂商分带字段包括 K3 `8x33`、K3 `8x200` 和 K5 `64x64` 的输入/输出指针、padding 与 notch。若输入/输出宽度超限，当前实现先按输出上限确定最少条带数，再增加条带数直到每个条带的实际输入宽度不超过 32；无法满足时在提交前报 `Unsupported`。

### 4.3 PPU 作为最末任务的清理

如果一次提交的**最后一个任务**是 PPU 任务，任务完成后核心不会自动回到可供下一个普通 job 使用的状态；直接提交下一个非 PPU job 会挂起（此前通过显式 `ACT_RESET` 和空转恢复验证）。作为对比，PPU 任务之后在同一个 job 内接 DPU/卷积任务的 chain 不需要额外复位。

本库的处理方式是：RK356x 池化编码器在每个 PPU 任务上设置 `RawTask::reset_after_submit`；`Program::submit` 仅在最后一个任务带该标志且提交成功后执行驱动的 `ACT_RESET`（action flags `6`）。这避免了独立 MaxPool 程序污染后续程序，同时不改变 PPU 后接普通任务的链。

### 4.4 验证覆盖与边界

- 板端 16 个 MaxPool 用例全部与 CPU 参考一致，覆盖 3x3/5x5、stride 1/2、不同 padding、C=16/32、K5 输出宽度限制、K3 大宽度水平分带，以及带 `align4` 尾部空间的输出。
- `ppu_cleanup` 回归测试验证：以 PPU 结尾的 Program 提交后，紧接着在新 Device 上运行 1x1 卷积能够正常完成。
- 当前仅支持 **MaxPool**；AveragePool 未实现。
- 仅支持方形 **3x3 和 5x5** 核；其他 kernel 报 `Unsupported`，待补充宽度限制证据后再开放。
- 输入/输出通道暂要求 `C % 16 == 0`；没有通道切分。
- 目前只做宽度分带，不切分高度；stride/padding 的测试覆盖以 3x3/5x5 的 s=1/2 和常见 YOLO padding 为主。未实现跨条带的输出重构（条带直接写完整输出平面）。
- 该路径是 RK3566 的证据；RK3588 的 PPU 字段/限制需在对应 SoC 后端另行验证，当前 RK3588 池化编码器报 `Unsupported`。

## 5. FP16 最近邻 2x Upsample（DPU）

用 FP16 Resize/nearest×2 的厂商模型抓取并验证了 RK3566 的 Upsample 路径。硬件把它实现为 **DPU + DPU_RDMA 的 DPU-only 任务**，输入从 RDMA 以 unpooling 方式读取，DPU 负责写回。

### 5.1 任务组织与布局

- 每个任务处理一个 C2=4 通道组（4 个通道）。C=16 产生 4 个任务，C=32 产生 8 个任务；任务 `enable_mask=op_enable=0x18`、`int_mask=0x300`，body 69 word。
- 厂商对前两个任务发完整 69-word 配置，其余任务发 7-word 的地址更新任务（重新 wake、改输入/输出地址并清零 `0x5020/0x502c/0x5038`）。本库对每个通道组都发完整 69-word 配置，已验证结果和后续 job 正常。
- 输入布局：`[C/4][align4(H*W)][4]` FP16；每个通道组的输入平面按 `align4(H*W)` 像素对齐。输出布局：`[C/4][4*H*W][4]` FP16（4*H*W 总是 4 的倍数，因此没有额外尾部）。
- 组 i 的输入地址偏移为 `i * align4(H*W) * 8` 字节；输出地址偏移为 `i * 32*H*W` 字节。
- 每个输入像素在输出中复制成 2x2 块（nearest，asymmetric/floor 语义）；这等价于 YOLO 的 2x nearest upsample。

### 5.2 寄存器

DPU（target `0x1001`）：

- `0x4004=0xe`；`0x400c=0x109`（feature mode）；`0x4010=0x44000002`（data format）；`0x4014=0`。
- `0x4020` = 输出地址（当前通道组基址）。
- `0x4024 = 2W*8`（输出行 stride 字节，W 为输入宽度）。
- `0x4030 = 2W-1`（输出 data cube 宽度）。
- `0x4034 = H-1`（**输入**高度；unpooling 硬件会把行数翻倍，因此这里不是 2H-1）。
- `0x4038 = (2W) | ((2W)<<16)`（NOTCH_ADDR，高低两个 16-bit 字段都写 2W）。
- `0x403c = 0x30003`、`0x4040=0x53`、`0x4050=0x126`、`0x4060=0x53`、`0x4070=0x383`、`0x4078=1`、`0x4084=1`。
- `0x40c0 = 32*H*W`（输出通道组的平面字节数；即 2W*2H*8）。
- 其余 `0x4044..0x40ac`、`0x4100..0x412c` 在完整模板中写 0。

DPU_RDMA（target `0x2001`）：

- `0x5004=0xe`；`0x500c=W-1`、`0x5010=H-1`、`0x5014=3`（每个任务固定 4 个通道）。
- `0x5018` = 输入地址（当前通道组基址）。
- `0x501c=1`、`0x5028=1`、`0x5034=1`。
- `0x5044=0xc041`（RDMA feature mode）；`0x5048=0x1249`（KERNEL 2x2、STRIDE 2、UNPOOLING_EN=1）；`0x5068=0x1010101`。
- 其余 RDMA 字段写 0。

### 5.3 限制与验证

- 当前只实现 **最近邻 2x**；其他 scale 和非最近邻模式报 `Unsupported`。
- 通道数要求 `C % 4 == 0`；每任务固定处理 4 个通道。
- DPU 宽度字段为 13-bit：`2W-1 <= 0x1fff`，因此 `W <= 4096`；高度字段 `H-1 <= 0x1fff`，因此 `H <= 8192`。输出平面字节 `32*H*W` 和地址必须落在 32-bit 窗口内。
- 输入必须是已经按 `align4(H*W)` 平面排布的 C2=4 布局；厂商在 H=5/W=5（P=25）时会在 Upsample 前插入一个恒等卷积来产生这个对齐布局，本库的内部入口要求调用方/前驱算子已经提供对齐布局。卷积/最大池化的输出平面 stride 也是 `align4(P)`，因此可直接衔接。
- 已对照厂商输出验证 H=4/W=4 C16、H=5/W=5 C16、H=4/W=4 C32 的全部输出（逐元素 0 差异）。
- 自研硬件测试覆盖 H=4/5/8/32/20、H=3,W=7、C=16/32/64，共 8 个形状，全部与 CPU 参考一致；另验证 Upsample→Conv1x1 链以及 Upsample-only Program 之后立即提交非 PPU job 能够完成。
- 目前只做单任务链；没有为超大空间/通道做额外切分，也没有实现其他尺寸的缩放。

## 6. FP16 Concat / Split（DPU copy）

FP16 厂商 Concat/Split 模型显示：**独立的 Concat 输出和 Split 输出在硬件上是显式拷贝**，由 DPU-only + DPU_RDMA 的拷贝任务完成，而不是仅靠地址视图。调用方图级优化可以让生产者直接写到拼接后的槽位（零拷贝），但库的独立 Concat/Split 算子必须产生物理上连续的输出缓冲。yolo.cpp RKNPU 后端已通过 `Device::create_feature_view` 实施该优化：Concat 的每个可别名输入由生产者直接写入拼接 Feature 的对应通道区，C2f/C3k2 的 Split 输入生产者直接写整段、Split 输出作为子视图并跳过 Split 拷贝。

### 6.1 任务组织与布局

- Concat：每个输入通道段对应一个拷贝任务；Split：每个输出通道段对应一个拷贝任务。任务 `enable_mask/op_enable=0x18`、`int_mask=0x300`，体为 69 word。
- 任务的通道字段 `C` 为当前输入/输出段的通道数；一次任务可以处理任意 `C`（受寄存器字段限制），不需要拆成固定 16 通道的任务。
- 输入布局默认使用**紧凑** `[C/4][H*W][4]` FP16；输出布局使用 `[C/4][align4(H*W)][4]` FP16。RDMA 读取输入时默认按紧凑的 `H*W*8` 字节通道组步进，DPU 写输出时使用 `align4(H*W)*8` 的平面 stride。
  - 在 H=5/W=5（P=25，align4=28）时，若把 aligned 输入当作紧凑输入读取，第二个 4 通道组会偏移 3 像素；按紧凑布局排布后全部一致。
  - 本库进一步支持 aligned 输入：设置 RDMA `0x504c=(align4(H*W)-H*W)*8`；已在 C16+C32+C16 5x5 和 Split C48→16+32 5x5 上与 CPU 一致。
  - 当 `H*W` 是 4 的倍数时（YOLO 的常见特征图尺寸），两种输入布局相同；非 4 倍数时二者不同。
- 输入指针偏移：`(channel_start/4) * H*W*8` 字节；输出指针偏移：`(channel_start/4) * align4(H*W)*8` 字节。Concat 各输入都从自己的缓冲区基址开始；Split 的输出各自有独立缓冲区基址。

### 6.2 寄存器

DPU（target `0x1001`）：

- `0x4004=0xe`；`0x400c=0x109`；`0x4010=0x48000002`；`0x4014=0`。
- `0x4020` = 当前输出段的基址。
- `0x4024 = align4(H*W)*8`，`0x40c0 = align4(H*W)*8`（输出平面 stride/表面步进字段均写该值）。
- `0x4030 = W-1`、`0x4034 = H-1`，`0x4038=0`。
- `0x403c = (C-1) | ((C-1)<<16)`，其中 C 为当前拷贝段的通道数。
- `0x4040=0x53`、`0x4050=0x2`、`0x4060=0x53`、`0x4070=0x383`、`0x4078=1`、`0x4084=1`。
- 其余 DPU 字段（`0x4044..0x40ac`、`0x4100..0x412c`）写 0。

DPU_RDMA（target `0x2001`）：

- `0x5004=0xe`；`0x500c=W-1`、`0x5010=H-1`、`0x5014=C-1`。
- `0x5018` = 当前输入段的基址。
- `0x501c=1`、`0x5028=1`、`0x5034=1`。
- `0x5044=0x14041`；`0x5048=0`；`0x5068=0x1010101`。
- 其余 RDMA 字段写 0。

### 6.3 限制与验证

- 当前仅实现**通道轴** Concat/Split；空间轴拼接未实现。
- 各输入/输出段通道数必须是 16 的倍数，单段不超过 8192 通道（寄存器字段宽度）。Concat 输出通道数为各输入段之和；Split 各输出段之和必须等于输入通道数。
- 输入可按紧凑或 aligned C2=4 平面布局提供（aligned 通过 RDMA `0x504c` gap 读取）。当前公开 API 仍由调用方为每个算子选择布局，尚未自动插入设备侧格式转换；YOLO 常见形状的两种布局相同。
- 宽度/高度字段为 W-1/H-1，W、H 均不超过 8192；输出平面 stride 必须落在 DPU 的 28-bit 字段内；全部地址须在 32-bit 窗口。
- 当前拷贝任务用 DPU-only 任务，不会留下 PPU 那种“最末任务需要复位”的状态；已验证拷贝任务之后立即提交卷积可正常完成。
- 已上板验证 10 个 Concat/Split 形状（C16/C32/C64 多输入、混合段长度、5x5 非对齐平面、32x32/20x20 大空间），全部与 CPU 逐元素一致；Concat→Conv1x1 链 0/512 差异。
- 厂商抓取确认了拷贝任务结构、字段和通道顺序；厂商图中允许生产者直接偏移写入的零拷贝方式尚未在库内实现，当前独立算子采用显式拷贝。

## 7. FP16 Add / Sub / Mul / Div / Max（DPU EW）

厂商 FP16 独立 Add/Sub/Mul/Div/Max 模型（两个模型输入、一个输出）都把逐元素运算实现为一个 **DPU-only + DPU_RDMA 的 EW 任务**。任务 `enable_mask/op_enable=0x18`、`int_mask=0x300`，体为 69 word，一次处理全部通道。

### 7.1 布局与任务字段

- 两个输入和输出都使用 `[C/4][align4(H*W)][4]` FP16 布局；`C` 为 16 的倍数（实测 C=16/32）。两个输入和输出形状相同，当前不支持广播或标量。厂商的 broadcast Add（[1,C,H,W]+[1,C,1,1]）也能走单任务 EW，但字段与同形状不同，尚未接入本库。
- 厂商 H=5/W=5 的 Add 模型会在 Add 前插入两个恒等卷积，把输入转换成 align4 平面；因此 Add/Mul 任务本身按 align4 输入布局读取。卷积、MaxPool、Upsample、Concat/Split 的输出也使用 align4 平面，可直接作为 Add/Mul 输入。
- DPU（target `0x1001`）：
  - `0x4004=0xe`；`0x400c=0x109`；`0x4010=0x48000002`；`0x4014=0`。
  - `0x4020` = 输出地址。
  - `0x4024 = 0x40c0 = align4(H*W)*8`。
  - `0x4030 = W-1`、`0x4034 = H-1`、`0x4038=0`。
  - `0x403c = (C-1) | ((C-1)<<16)`。
  - `0x4050=0x2`、`0x4060=0x53`、`0x4078=1`、`0x4084=1`；`0x4040`/`0x4048`/`0x4070` 随运算变化，见下表；其余模板字段为 0。
  - 运算配置（厂商 H8W8 C16 抓取）：

| 运算 | EW `0x4070` | `0x4010` data format | `0x4040` | `0x4048` | RDMA `0x5044` | 语义 |
|---|---:|---:|---:|---:|---:|---|
| Add | `0x100002d0` | `0x48000002` | `0x53` | 0 | `0x14041` | A + B |
| Sub | `0x100002d0` | `0x48000002` | `0x42` | `0xbc000000` | `0x14041` | 硬件 second − first；编码器交换地址实现 A − B |
| Mul | `0x100002c4` | `0x48000002` | `0x53` | 0 | `0x14041` | A × B |
| Div | `0x100003d8` | `0x24000002` | `0x53` | 0 | `0xc041` | A ÷ B |
| Max | `0x100002c0` | `0x48000002` | `0x53` | 0 | `0x14041` | max(A, B) |

  - 注意 Sub 的 `0x4048=0xbc000000` 不能漏；漏掉时输出不是 A-B（实测接近原值而非差值）。Div 的 `0x4010`/`0x5044` 与 Add 系列不同，但输出仍是 FP16 的 C2=4 平面布局。
- DPU_RDMA（target `0x2001`）：
  - `0x5004=0xe`；`0x500c=W-1`、`0x5010=H-1`、`0x5014=C-1`。
  - `0x5018` = 第一操作数地址；`0x5038` = 第二操作数地址。Add/Mul/Div/Max 按 A/B 顺序；Sub 为得到 A-B 会交换这两个地址。
  - `0x501c=1`、`0x5028=1`、`0x5034=0x40000004`。
  - `0x503c = align4(H*W)*8 - 8`；`0x5040 = align4(H*W)*8`。
  - `0x504c = (align4(H*W) - H*W) * 8`：输入平面尾部 gap。P 是 4 的倍数时为 0；P=25 时为 24（即 3 个像素 × 每像素 8 字节）。
  - `0x5044` 随运算变化（上表）；`0x5048=0`、`0x5068=0x1010101`；其余 RDMA 字段为 0。

### 7.2 关键发现：输入平面 gap

FP16 的 EW 任务默认按紧凑 `H*W` 个像素的步进遍历输入通道组，而内部输入平面按 `align4(H*W)` 对齐。H=5/W=5（P=25）时，厂商 Add 任务在 RDMA `0x504c` 写 `0x18=24`；本库若漏写该字段，第二组起的每个 C2=4 通道组会读到前一组尾部 padding，表现为整体偏移 3 像素（例如第二个通道组的第 0 个像素读到 0，第 3 个像素才是第一个真实值）。写入 gap 后 H=5/W=5 和 H=3/W=7 的 Add/Mul 全部与 CPU 一致。对比之下，厂商的 Concat/Split 拷贝抓取没有设置该 gap（紧凑输入）；本库在该拷贝任务中支持把 `0x504c` 设为同样的 gap 以读取 aligned 输入，已在 5x5 aligned 用例验证。

### 7.3 验证与边界

- 板端 16 个用例全部与 CPU 参考一致：Add/Sub/Mul/Div/Max 8x8 C16、Add/Mul 8x8 C32、Add/Sub/Mul/Div 5x5 C16、Max 3x7 C16、Add 3x7 C16、Mul 20x20 C32、Div 8x8 C32、Add 32x32 C16。Add/Sub/Max 容差 3e-3（Div 2e-2）。
- EW 程序结束后立即提交卷积任务可正常完成。
- 当前实现同形状 FP16 Add/Sub/Mul/Div/Max；广播、标量运算和融合后处理未实现。
- 通道数要求 16 的倍数且不超过 8192；宽高不超过 8192，输出平面 stride 和地址须满足 DPU/RDMA 字段及 32-bit 地址窗口。
- 该路径是 RK3566 的证据；RK3588 元素级编码器仍为 `Unsupported`。

## 8. Softmax 与 attention 的当前限制

### 8.1 厂商 Softmax 的行为

生成了多个 FP16 ONNX Softmax 模型并在厂商 runtime 2.5 上运行：

- `[1,16,8,8]`、axis=3；
- `[1,16,8,8]`、axis=1；
- `[1,1,8,8]`、axis=3。

三者均能构建并在 runtime 中返回正确数值，但 capture 工具记录到的 **NPU submit 数量为 0**。也就是说厂商 runtime 在 RK3566 上把 Softmax 执行在 CPU 上，没有生成任何 NPU 任务。本地 `rk3568-npu` 参考栈（Mesa/Teflon）也明确把 Softmax 留在 CPU。

### 8.2 相关原语的厂商 offload 情况

为了判断自定义 NPU Softmax 的可行性，进一步抓取了以下 FP16 ONNX 模型：

- **Sigmoid**：`[1,16,8,8]` 运行成功且产生 NPU 任务（3 个）：两个 584-word 的 LUT loader 任务（`enable_mask=0x18`）加一个 89-word 的 DPU/DPU_RDMA/PPU 激活任务（`enable_mask=0x38`、`int_mask=0xc00`、EW `0x4070=0x300`、LUT 配置 `0x4108=0x68`、`0x410c=0x50500`、`0x4110=0xffffc000`、`0x411c=0x4000`、`0x4120=0x5a43`、`0x4124=0x16`）。这说明 DPU LUT 表是可由 loader 装载的。
- **Sub / Max / Div**：均为单个 DPU EW 任务，配置见第 7 节。
- **Broadcast Add**（`[1,16,8,8] + [1,16,1,1]`）：单个 DPU EW 任务，`0x4070=0x2d0`（无 `0x10000000`），RDMA `0x5034=0x4`、`0x5040=0x8`、`0x503c=0`；说明 EW 支持某种形式的广播，但字段与同形状不同。
- **ReduceSum**（axis=3）：运行成功但被编译成 **33 个 conv 任务**（32 个小任务 + 1 个输出任务），不是单一归约原语。
- **Exp**、**ReduceMax**（axis=3）和上述 **Softmax**：均能运行并返回正确数值，但抓取到的 NPU submit 数为 0，即 runtime 在 CPU 上执行。

### 8.3 硬件与当前库的结论

- RK3566 的寄存器地图中未发现独立的 softmax/exp/reduction 单元；但 DPU 的 LUT 可装载、EW 支持 Add/Sub/Div/Max 和（厂商模型所示的）广播、PPU 支持 max/avg pooling。理论上可以把 Exp LUT、归约、广播、除法和布局转换组合成自定义 NPU Softmax；其中 Exp LUT 的表格式/缩放和逐行 max 归约尚未验证，ReduceSum 目前只能依赖复杂 conv 分解。当前库没有实现这些组合。
- 本库明确禁止 CPU 回退，因此 Softmax 不能像厂商 runtime 那样在主机执行。当前没有实现 NPU Softmax，未来的公开 API 应将 Softmax/完整 attention 报为 `Unsupported`，直到另行设计并验证自定义多阶段 NPU Softmax。Sub/Div/Max、可编程 LUT 和广播支持使其在原理上更可行，但仍需要大量新算子和布局工作。
- 内部 FP16 MatMul 已覆盖 attention 形状（如 M=400,K=32,N=400）并可直接输出 FP16 特征布局，但**仅 MatMul 不能构成 attention**：还需要 Q/K/V 重排、transpose/head 拆分、Softmax 和后续 MatMul/输出重排。
- 这是当前目标中“覆盖 YOLO11/26 注意力原语”的主要阻塞。目标保持 active；如果坚持无 CPU 回退，需要投入自定义 NPU Softmax 的实现，否则只能将其保持 `Unsupported`（YOLO11/26 的完整 attention 不在当前已验证覆盖范围内）。

## 9. 内存一致性与 BO 分配

- 驱动 BO 是可缓存的。厂商 runtime 的 `MEM_CREATE` 使用 `flags=0x403`（数据/输入 BO）或 `0x40b`（任务 BO，额外 kernel mapping `0x8`），`core_mask=1`。
- 缓存维护使用 ioctl `0x45`（`MEM_SYNC`，请求大小 0x20）：
  - `flags=0x1`：CPU → device（clean，提交前）；
  - `flags=0x2`：device → CPU（invalidate，提交后读回）；
  - `flags=0x3`：两者（分配/清零后）。
- 厂商 runtime 的顺序是 memcreate→memmap→`MEM_SYNC(0x3)`，提交前对任务/寄存器/输入做 `0x1`，提交后对输出做 `0x2`。`size` 使用驱动记录的请求长度，不能超过它；本库使用页对齐分配，但 `MEM_SYNC` 提交 `user_size`（原始请求字节数），超过时会返回 `EINVAL`。
- 本库修复前没有 `MEM_SYNC`，且 BO flags=0：NPU 会偶尔读不到 CPU 刚写入的任务描述符/输入，表现为 task counter 0、submit 超时，之后该进程的后续 job 持续超时。已知良好的厂商任务通过本库 replay 也会超时，证明不是算子编码问题。现在使用 profile 的 cacheable 分配标志，分配后做 `0x3` 同步；host 访问边界做缓存维护（`Buffer::write` 后 `0x1`，`Buffer::read` 前 `0x2`），`Program::submit` 不再重复遍历 retained 缓冲。命令缓冲按 Program 缓存并按 generation 失效。完整 `ctest` 连续通过。直接对 flags=0 的 BO 做 `MEM_SYNC` 会返回 `EINVAL`。
- 设备分配后仍先清零整个 BO，再同步；这保证 NPU 读到的行/原子填充区是确定的零，同时不会留下覆盖 NPU 结果的脏 cache line。

## 10. 独立 LUT 激活（Sigmoid）与 Exp 基础

- 厂商对对齐的 Sigmoid 模型生成 3 个任务：两个 584-word LUT loader（LE 表 `0x4100=0x20000`，LO 表 `0x4100=0x30000`），再加一个 DPU/DPU_RDMA/PPU 激活任务（`enable_mask/op_enable=0x38`、`int_mask=0xc00`）。对该任务，PPU 将其视为 4 通道视图：给定总元素数 `C*align4(H*W)`，`pixels4=C*align4(H*W)/4`，取最小行数 `r` 使 `pixels4%r==0` 且 `pixels4/r<=128`，PPU 宽/高字段为该分块的 `w-1/h-1`；PPU 还使用固定常量 `0x6038=0x603c=0x5da8`。本库没有采用这条 PPU 路径。
- 对 H=W=5 的非对齐形状，厂商插入额外的 identity conv/转换任务，但其中出现可复用的 **DPU-only LUT** 和 **FP32→FP16 转换** 两个任务。本库改用这一 DPU-only 组合，对所有 aligned Feature tensor 通用：
  - LUT 任务：`enable_mask=0x18,int_mask=0x300`，`0x4004=0x5004=0x30`，`0x400c=0x109`，输出格式 `0xa8000002`（FP32 LUT 域），`0x4024=0x40c0=align4(H*W)*16`，W/H/C 字段分别为 `W-1/H-1/C-1`；`0x4060=0x48,0x4064=0x80000000,0x4068=0x69120000,0x4070=0x300`；LUT 配置 `0x4108=0x68,0x410c=0x50500,0x4110=0xffffc000,0x411c=0x4000,0x4120=0x5a43,0x4124=0x16`；RDMA `0x5044=0x14041`，aligned FP16 输入的 gap `0x504c=(align4(H*W)-H*W)*8`。
  - 转换任务：`0x4010=0x54000002`，`0x4024=0x40c0=align4(H*W)*8`，`0x4040=0x42`，`0x4048=0x4068=0x1da80000`（Sigmoid 的 1/32768 缩放），`0x4070=0x383`；RDMA `0x5044=0x2c041`，中间 FP32 的 gap `0x504c=(align4(H*W)-H*W)*16`。
  - 程序使用 job flags `0x1`（PC-only），中间缓冲为每 4 通道组 `align4(H*W)*16` 字节的 FP32 LUT 域数据，由转换任务写回 FP16 Feature tensor。
  - 表数据：`src/arch/rk356x/sigmoid_lut.hpp` 中 LE/LO 各 514 项，取自 `ref_sigmoid` 抓取；loader 的 584-word 结构及 `0x4100` 分支选择与 SiLU loader 相同。
- 板端验证：C=4/8/16/32，H/W 覆盖 5x5、6x6、8x8、4x4、8x10 等 aligned 形状，Sigmoid 与 CPU 的最大误差约 `4.7e-4`，与厂商 Sigmoid 参考一致。`Program::sigmoid` 已通过 `program_api` 测试。
- **Exp LUT 已生成并验证**：在 standalone Sigmoid 的输入缩放和 LUT 配置下，用自定义 ramp 表探测得到表节点映射：LE 表第 i 项对应 `x ≈ -6.31104 + 0.01232895*i`（x≤0），LO 第 i 项对应 `x ≈ 0.000102 + 0.01232865*i`（x≥0）。因此生成 LE 表 `Q15(exp(x))`（i=0..512），LO 在 x>0 截到 32767；x=0 使用 LO[0]，LE/LO 的最后一项保留 vendor framing 的“entry1 重复”。硬件在 x∈[-6,0] 的 Exp 与 CPU 最大绝对误差约 1.1e-3（相对误差 <0.7%，`tests/test_exp_lut.cpp`）。该表在 `src/arch/rk356x/exp_lut.hpp`，仅覆盖 x≤0；另在 `src/arch/rk356x/exp2_lut.hpp` 生成同一节点映射下的 `Q15(exp(2*x))` 表，Softmax 将输入预缩放为 `scale/2` 后直接查该表得到 `exp(scale*(input-max))`，删除原先的 `exp(x/2)^2` 平方 pass（每 head 省一次全张量 Mul）。逐行 max/sum 归约、广播和 Softmax 已实现；Feature↔normal 转换与 QK+Softmax 也已验证，PV 仍需一次逻辑转置。

## 11. Softmax 归约、广播与布局研究

- **Per-channel 广播 EW（已实现并验证）**：
  - 硬件直接支持 Add/Mul/Div/Max：Add `EW_CFG=0x2d0`、Mul `0x2c4`、Max `0x2c0`、Div `0x3d8`（Div 的 data format `0x24000002`、RDMA feature `0xc041`）。B 操作数必须是**紧凑** FP16 per-channel 向量 `[C]`：B RDMA `0x5034=4`、`0x503c=0`、`0x5040=8`。已验证 Add/Mul/Max 精确、Div 最大误差约 3.3e-4。
  - 若使用对齐 `[C,1,1]` Feature（plane stride 32）并设置 B stride 32，只有第一个 C2 组正确；因此公开 API `Program::binary_broadcast` 要求 `channel_vector` 为 Contiguous FP16 `[C]`。
  - Sub **不能**直接这样实现：硬件 direct broadcast Sub 实测输出 `B-A`；厂商对 Sub/Div 采用一个 113-word 的 depthwise-1x1 + DPU 展开任务先把 B 展开成完整 `[C,H,W]`，再走同形状 EW。Div 的硬件直接广播虽然可用，但厂商编译器仍选择展开。本库当前对 broadcast Sub 返回 Unsupported，A-B 需要展开或取反方案。
- **DPU EW 的广播能力**：厂商 FP16 Add 的实测抓取显示：
  - 同形状 Add：`0x4070=0x100002d0`，第二操作数 RDMA `0x5034=0x40000004`、`0x503c=plane-8`、`0x5040=plane`。
  - Per-channel 广播 `[C,H,W] + [C,1,1]`：单个 DPU EW 任务即可，`0x4070=0x2d0`，`0x5034=4`、`0x5038=B`、`0x503c=0`、`0x5040=8`、`0x5044=0x14041`。
  - 空间广播 `[C,H,W] + [C,1,W]` 或 `[C,H,W] + [C,H,1]`：硬件 EW 不能直接完成；厂商会先插入一个 113-word 的 identity conv 任务把 B 展开成 `[C,H,W]`，然后再执行同形状 Add。因此软注意力中若归约结果按 H/W 方向broadcast，不能假设 DPU EW 原生支持。
- **纯 NPU Softmax 的候选布局**：
  - 普通行主序分数矩阵 `[keys][queries]` 与 C=4 平面等价（H=keys、W=queries/4，4 个 lane 对应相邻 query）。对该视图做沿 H 的 PPU 归约理论可行，但需要 PPU 支持 C=4 的矩形/大核归约；归约结果的 H 向广播需要 MatMul outer-product 或厂商式 identity conv 展开。
  - 原生 C 布局 `[queries/subN][keys][subN]`（channels=queries、H=keys）可直接用 PPU 沿 H 归约，并且归约结果可按 channel 广播（DPU EW 已支持）；但该布局要作为 PV MatMul 的输入时，B/A native 布局不匹配，仍需布局转换。
  - 本地 RK3588 开源 attention 实现采用 native block-8 分数布局 `[span/8][m][8]`，用 MatMul 的 `E@1` 列计算行和并交给 CPU 做最终除法，行 max 也在 CPU；其布局链路和 LUT 思路可参考，但它的 CPU 归约不满足本项目“纯 NPU、无 CPU 回退”的要求。
- **MatMul 布局转换的新证据（本轮抓取）**：
  - 官方 MatMul 的 `B_layout=2`（转置 B）在 RK3566 上没有专用硬件模式：runtime 先发出两个 69-word DPU copy 任务和两个只改地址的 7-word 任务，把 B 重新打包成 native 块，再执行普通 MatMul。copy 任务使用 `RDMA_SRC_DMA_CFG 0x5048=0x600000`（LINE_NOTCH_ADDR 非零）和负的 `RDMA_SURF_NOTCH 0x504c=0xfffffc80`，输出几何为 `W=4,H=8,C=16` 的 feature 块。这给出了一条**设备侧 strided copy/转置打包**的候选路径，可用于动态 activation 的布局转换，而不必依赖 CPU 预处理。
  - 官方 MatMul 的 `B_layout=0`（normal B）抓取中任务体与 native B 相同，说明 runtime 在任务之前用 CPU/内部缓冲完成了 B 打包；也就是说任务体本身没有可直接复用的 B-normal 硬件模式，dynamic B 仍需要显式布局转换。
  - `AC_layout=1`（native A/C）可以生成单任务，寄存器差异集中在 CNA A/C 的 stride/geometry（如 `0x1010`、`0x1020`、`0x1028`、`0x1044`、`0x107c/0x1080/0x1084`）、CORE `0x3010` 和 DPU 输出布局；该演示在 M4/K64/N32 上报告了数值错误，因此尚未验证或接入本库。
- **设备侧 B 打包原语（已实现并验证）**：
  - `Program::pack_matmul_b_transposed` 接收连续 FP16 `[N,K]`（B^T normal）并写入 native B `[N/8][K/16][8][16]`。每个 N-group（8 行）一个 DPU-only 任务：DPU/RDMA 视图 `W=4,H=8,C=K/4`，输出 plane bytes=256，源/目标按 `16*K` 字节步进。
  - `RDMA_SRC_DMA_CFG 0x5048 = (K/4-4) << 19`（line notch）；`RDMA_SURF_NOTCH 0x504c = -(14*K)`（K16/32/64/128 分别对应 `0xffffff20/0xfffffe40/0xfffffc80/0xfffff900`）；RDMA `0x5034=1,0x5044=0x14041`。仅设置这些字段即可把 `[N,K]` 行主序重排成 native B 块。
  - 板端验证：K=16/32/64/128、N=8/16/32，打包结果与 host `pack_matmul_weight_fp16` 逐字节一致；作为内部 FP16 MatMul 的 B 布局原语使用；`program_api` 只验证打包结果与 host 打包逐字节一致。
- **PPU MaxPool 的 C=4 / 矩形核扩展（本轮验证）**：
  - 放宽到 `C % 4 == 0` 后，C=4 的 K3x1、K1x3、K4x1、K8x1 MaxPool 与 CPU 一致；C=4 的 K8x1 s8 16x100 宽度分条也通过，说明 C=4 可用于沿 H 的行归约。
  - 实测 K16/stride16 在输出高度为 1 时可用，但输出高度为 2（32x8 输入）时提交超时；因此编码器将 kernel、stride 限制为 ≤ 8。Softmax 的行 max 可用链式 K8x1 MaxPool 实现。
- **Wout=1 卷积（已验证）**：
  - 厂商对 5x3、K3、pad0 的 dense conv 只发出一个普通 conv 任务；与同配置 Wout=2 相比，差异仅为 Wout 相关字段：`CNA 0x1028=wout`、`0x102c=wout*out_rows`、`CORE 0x3010` 的低位 `wout-1`、`DPU 0x4030=wout-1`、`0x4024/0x40c0` 按 `align4(Hout*Wout)` 计算。现有编码器公式完全吻合，移除 `wout<2` 限制后即工作。
  - 板端验证了 C16/N8、5x3、K3、s1/p0（compact/aligned、有/无 bias）以及 s2/p0，结果均与 CPU 一致；Wout=1 不再属于未支持几何。
- **AveragePool / GlobalAveragePool 的厂商实现（本轮抓取）**：
  - 普通 AveragePool（K3s1p1、K5s1p2，C16 8x8）在厂商 runtime 中**没有 NPU submit**，由 CPU 执行。
  - GlobalAveragePool 由 toolkit 降成**两个 CNA/CMAC/DPU conv 任务**（每个 133 words），不是 PPU；因此 RK3566 的 sum/avg 归约应优先考虑 conv/depthwise/MatMul 路线，而不是假设 PPU 平均池化可用。
  - 按本地 rocket 的 INT8 配方，在 FP16 上启用 PPU avg（`0x6024=0x10`、RECIP=65536/k、pad=0）实验时输出全零；改成 `0x6024=0x00` 则提交超时。因此当前不公开 `avg_pool2d`，以免留下不可用 API。
- **首层 C=3 紧凑通道卷积（已实现并验证）**：
  - 输入是 **NHWC 紧凑 FP16**：每个像素 3 个通道连续；硬件按 `ceil(3W/4)` 个 4-lane 组读取一行，因此实际行存储为 `ceil(3W/4)*4` 个元素（最后组补零），而不是简单的 `align4(W)*3`。两者只在部分 W（如 3、4、8、16、20）相等；W=5 时厂商 runtime 的 `align4(W)*3` 输入与硬件行步长不一致，抓取到的厂商模型输出本身也不正确。本库按硬件行步长打包。
  - 权重是紧凑 C4 布局 `[N/8][K*K][8][4]`（通道 3 补零），不是 `[tap][N][4]`；N=16 时若按后者会失败，N=8 时两者偶然相同。
  - CNA 字段：`0x100c=0xa220`；`0x1010` 仍按 grains 公式；`0x1018=band.in_rows*W*9`（**按 band**，不是整张图 H*W*9）；`0x1024=(3-1)<<16|4 = 0x20004`；`0x1044=align4(W)<<16 | ceil(W*4/16)`；`0x107c=ceil(3W/4)`；`0x1084=align4(W)<<16 | band.in_rows`；`0x1088=4`；`0x1030=N*4*K*K*2`、`0x1034=4*K*K*2`、`0x1038=(K<<24)|(K<<16)|N`；`0x1020=(W<<16)|band.in_rows`、`0x1028=Wout`、`0x102c=Wout*band.out_rows`。其余 CMAC/CORE/DPU 字段同普通 dense conv。
  - CBUF banding：紧凑输入在 CBUF 中按 C4 行展开，band 容量必须按 `W*4*2` 字节/行计算（不是源紧凑行的 `ceil(3W/4)*4*2`）；band 源指针仍按紧凑行字节数前进。H=320、W=128、K3、s2、p1 时厂商分成 224/97 个输入行的两个 band（输出 112/48 行），本库按此规则复现并通过。
  - 接口：`Device::pack_compact_c3_nchw_fp16`、`Device::pack_conv_weight_c3_fp16`、`Program::conv2d_compact_c3`；输出为普通 N 通道 Feature tensor。当前支持 dense、可选 FP32 bias（独立重载）和可选融合 SiLU；不支持 depthwise。已验证 W5/W20/N8/N16/Wout1、H320xW128 banding，以及 bias-only、bias+SiLU、SiLU-only（SiLU 最大误差约 5e-4）。
- **DPU 几何变换转置实验（负结果）**：
  - 构造单 DPU copy 任务，RDMA 源几何 `W=T,H=G,C=4`（读 `[G][T][4]`）、DPU 输出几何 `W'=G,H'=T,C'=4`（写 `[T][G][4]`），期望完成 C2=4 特征到 normal 的转置。
  - 实测（G=4,T=8,C=4）输出是源数据的线性顺序拷贝，而不是 H/W 对调后的转置；说明 DPU 不会因为源/目标几何不同而执行转置。布局转换仍需利用 line/surface notch 的外层重排，或引入 EW/shift/conv 等新机制。
- **纯 NPU Softmax（已实现并验证）**：
  - `Program::softmax` 处理 `[C][H][1]` Feature，要求 `C%16==0`、`H<=1022`，每个通道沿 H 归一化。算法全在 NPU：`Sub(input,input)` 生成全形状零 → 链式 PPU MaxPool(K8x1, stride8, 每级 pad_bottom 补齐) 求行 max；DPU copy 将 `[C,1,1]` 对齐特征（plane stride 32）压成紧凑 `[C]`（输出 plane stride 8、RDMA 输入 notch 24）；`broadcast Add(0, max_compact)` 得到全形状 max；`Sub(input, full_max)` 得 `x-max`；`broadcast Mul(shifted, 0.5_compact)`；内部 Exp2 LUT（直接输出 exp(2*u)，不再平方）；链式 depthwise 3x3（中心列 ones、stride3、pad_left/right1、每级 pad_bottom）求行 sum；同样压成紧凑 sum、`broadcast Add(0,sum_compact)`；最后同形状 Div。
  - 归约原语在 H=2..400 已分别验证 CPU 精确；Softmax 在 C=16/32、H=1/2/3/8/9/16/31/64/400 验证，最大绝对误差约 8.5e-4，通道和误差约 7.5e-4（`test_softmax`）。限制：仅 `[C,H,1]` 布局、C%16、H≤1022；其他 attention 布局由 transpose/head 方案另行处理。
  - 该实现不需要广播 Sub：max/sum 先广播成全形状 max/sum，再用已支持的同形状 Sub/Div 完成；因此目前公开的 broadcast Sub 仍报 Unsupported。
- **C=8 输入 / N=4 输出 dense conv（已实现并验证）**：
  - 权重打包器接受 `C==8` 与 `N==4`：目标布局仍按硬件原子补零为 `[Npad/8][Cpad/16][K*K][8][16]`，`Cpad=16`、`Npad=8`；调用方必须使用更新后的 `pack_conv_weight_fp16`。
  - 编码器包装：C=8 时分配对齐 C16 临时输入特征（分配时已清零），用 DPU channel copy 把前8通道写入前两个 C2 组，再按标准 C16 权重（多出的通道权重为0）运行普通 conv；N=4 时以 N8 运行到临时输出，再用 DPU copy 只取前4通道到真实输出。copy 使用与 concat/split 相同的 69-word DPU 任务、`0x504c` 输入 notch；所有运算仍在 NPU，仅 N=4 的 bias 由 host 读取 4 个常量并写入 8 个缓冲值（静态权重重排）。
  - 支持可选 bias 和融合 SiLU（中间 N8 的未使用输出经零权重/零 bias 后为0，再裁切）。已验证 C8→N16/N8、C16/C32→N4、带bias、融合SiLU 以及 C8→N4；除 SiLU 最大误差约2.7e-3外均为0（`test_conv_lowc`）。
- **独立 SiLU/ReLU（已实现）**：`Program::silu` 由独立 Sigmoid LUT（内部临时特征缓冲）+ DPU EW Mul 组成；`Program::relu` 由 `Sub(x,x)` 生成零特征 + EW Max 组成。要求 aligned Feature 且 `C%16==0`；C=16/32 的 H8W8/H5W5/H4W4 均通过，C=8 报 Unsupported。Tanh 尚未实现（当前 YOLO 图不需要）。

- **待实现**：
  - 将该原语泛化到一般 normal `[K,N]`、A/C native 及 head/reshape/transpose 布局；
  - 实现基于 conv/depthwise/MatMul 的 sum 归约（PPU MaxPool 的 C=4、矩形核和宽度分条已支持，可用于行 max）；
  - 实现可用的 H/W 向广播（MatMul outer product 或 identity conv 展开）或采用 per-channel 布局并配配套布局转换；
  - 已完成 Feature 逻辑转置、单 head attention、C2PSA 多头 attention、PSABlock residual/FFN、C2PSA wrapper、SPPF 完整块和大 C MaxPool/Upsample 回归（ctest 27/27）；
  - 由用户在 yolo.cpp 项目中完成后端接线与 YOLO11/26 端到端模型验证（本库不修改 yolo.cpp）。

## 12. 参考与限制

- 本地 `rk3568-npu` 的 MIT 代码和本地 INT8 抓取用于理解 INT8 通道平面、任务链和寄存器背景，但没有把 Mesa/TFLite 引入本库。
- 公开的 RK3588 `rockchip-npu-notes` 对精度码、DPU 写回和 CBUF 概念有参考价值，但其数据和寄存器位置与 RK3566 不完全相同（例如本机 FP16 的 feature C2=4、N 组=8、K 组=16），只能用来提出问题，不能直接作为 RK3566 结论。
- 本地合成的 `.rknn`、抓取 BO 和工具链环境都在 `/tmp`，不进入仓库，也不被构建产物链接。库的测试使用合成内存和自研命令，不需要模型文件。

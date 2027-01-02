# RK3588 NPU 后端适配记录

更新日期：2026-12-30。

## 1. 结论与边界

本库按“一个公共 API、多个 SoC 架构后端”适配。公共 `Device`、`Buffer`、
`Tensor`、`Program`、host I/O 和测试组织复用了 RK356x 的已有代码；硬件相关
部分放在 `src/arch/rk3588/`，没有把 RK3566 的寄存器位域写进通用层。

当前 RK3588 已实现：

- SoC 识别与 3 核 / 12 × 32 KiB CBUF / PC `amount_scale=2` profile。
- C2=8 的 RK3588 FP16 Feature host 布局：`[align8(C)/8][H][W][8]`，当前平面无
  尾部 padding，`Compact` 与 `Aligned` 物理大小相同。逻辑 C 可以不是 8 的
  倍数（例如 YOLO26 的 C=4 box 头）：存储向上补齐到 8 通道原子，pack/unpack
  只暴露且只读取逻辑 C 个通道。
- MatMul 权重 host 打包：输入 normal `[K][N]`，输出
  `[Npad/16][Kpad/32][16][32]`，其中 `Npad=align32(N)`、
  `Kpad=align32(K)`，padding 清零。
- 单核 FP16 MatMul 编码器：
  - 支持 normal A `[M][K]` 与 native A Feature `[C=K][M][1]`；
  - 输出 native-D Feature `[C=N][M][1]`，布局为 `[N/8][M][8]`；
  - native A 允许 `K % 16 == 0`（权重补零到 32）与 `N % 8 == 0`（输出尾部
    使用 Feature 32 通道 padding）；normal A 要求 `K % 32 == 0`；
    `K/N <= 8192`、`1 <= M <= 65535`；
  - M 按 CBUF 预算自动切 task（native 与 normal 路径各自计算），多 task
    通过既有 PC chain 提交；
  - 暂不支持 M/N/K 通道切分、split-K、融合 bias/SiLU/EW 或 PPU 收尾。
- 单核提交适配：`subcore_task[]` 显式路由到 core 0；BO 复用厂商标志
  `0x403`（任务描述符另加 kernel mapping `0x8`），`mem_core_mask=1`；
  PC chain 由通用 `Program` 按 `amount_scale=2` 生成。profile 的
  `subcore_task_slots` 为 5：驱动在 1/2 核时读取 `subcore_task[0..1]`，
  在 3 核时读取 `subcore_task[2..4]`（见 rknpu 0.9.8 `rknpu_job.c`）。
- 三核并行调度（实机验证）：编码器把互不依赖、写不重叠的任务放入一个
  并行组（`ProgramAccess::ParallelScope` / `RawTask::parallel_group`）。
  `Program::submit` 把并行组轮询分配到 1/2/3 个核（`Program::set_core_limit`
  可限制核数，1 表示禁用），每个核内是一条以终止 tail 结尾的独立 PC 链，
  组与组/串行任务之间用同步 ioctl 屏障隔离依赖。当前 MatMul 的 M tile、
  concat 的输入段、split 的输出段、卷积 band/tile、attention 的
  FeatureToNormal/NormalToFeature、Softmax 的逐元素通道带、Softmax 行 max
  的同核通道链、大尺寸逐元素算子、Upsample 的通道组以及目标已清零且
  元素数≥20000 的 MatMul B 打包数据拷贝均标记为并行组。
  并行调度带 PPU 边界保护：若上一条任务设置了 `reset_after_submit`（PPU），
  下一次 `begin_parallel` 不会开启并行组，而是留在串行切片中，避免切片以
  PPU 结尾导致约 100 ms 的驱动复位；后续算子仍可正常并行。对紧随 PPU 的
  大 SiLU 卷积（MACs≥40M、转换可融合），卷积编码器会先追加一个极小的
  串行 1×1×8 DPU 拷贝任务，使前一切片以非 PPU 任务结尾，然后卷积 band 与
  对应转换在同一个并行组内按核执行，避免 SPPF 卷积被边界保护强制留在
  单核。
- FP16 DPU+DPU_RDMA 逐元素（实机验证）：同形状 `Add/Sub/Mul/Max`，
  feature 使用独立的 W/H 字段（`H`/`W` 各 ≤8192），`EW_CFG` 由 add/sub/max
  的 ALU 码和 mul 的乘法路径组成，要求 `C%8==0`、`C<=4096`。
  `relu` 通过通用 `Sub(x,x)`+`Max` 组合已在实机通过（`8x8x16`、`20x20x32`）。
  `Div` 的候选配置在板上返回全零或实际执行乘法，未找到可用配置，保持
  `Unsupported`。独立的逐元素算子在 `C>=16`、`C%8==0` 且不在已有并行组内
  时，会按 8 通道带拆成最多 3 个并行任务：`C>32` 与 `C=16` 的门槛为
  409600 元素，`C=32` 的门槛为 204800 元素，其他小于 32 的通道数门槛
  保持 512000 元素；更小的尺寸保持单任务串行。该路径让高分辨率残差 Add
  使用多核，同时避免 C16/C32 小尺寸 Add 的并行开销。逐元素任务还支持
  `ElementwiseJob::plane_stride_bytes`：在大特征的空间 band 上执行时，视图
  按 band 行偏移，`0x40c0` 写完整平面字节数，A/B RDMA notch `0x504c`/
  `0x506c` 写 `(全高 - band 行数) * W * 16`，`0x4024`/`0x5040` 保持 band
  平面步长（用完整平面步长写 `0x4024`/`0x5040` 会写错通道平面）。卷积融合
  残差 Add 因此每个 band/tile 只发一个 EW Add 任务覆盖其全部 8 通道平面，
  宽输出任务数大幅下降（如 yolo26s SPPF.cv2 的 512 通道 3 band 从 192 个
  Add 任务降至 3 个；该切片总任务 198→9，位置编码/残差切片 30→9）。
- RKNN Toolkit2 逆向核对（2026-12-30）：在 arm64 上使用 rknn-toolkit2 2.5.0，
  构造 ONNX 的纯 Conv、Conv+Add、广播 Add 等模型并转换；`.rknn` 中的寄存器
  命令与 AXRKNPU 的 64-bit `encode_register` 布局一致，可直接解码。确认
  同形状 EW Add 为 `DPU 0x4070=0x108202c0`，广播 Add 为 `0x8202c0`，
  同形状 ERDMA 为 `0x5034=0x40000008`、`0x5044=0x17849`（广播模式为
  `0x5034=8`、`0x5040=16`）。工具链会按高度切 EW 空间带：带高写入
  `DPU 0x4034/0x405c` 与 `RDMA 0x5010`，指针按行偏移，`0x504c` 是
  A/MRDMA 的 notch（`(H-band_rows)*W*16`），非广播 B 的 notch 在
  `0x506c`；Add+Relu 可合成一个 EW 任务（`EW_CFG=0x108200c0`）。Conv+
  残差 Add 没有被编成 Conv EW 融合：只有残差等于下一 Conv 输入时折叠进
  权重中心 tap，否则生成独立 EW Add。基于该寄存器依据实现的逐元素空间带
  并行精度通过，但对当前 YOLO 模型没有稳定收益，因此没有启用，代码仍按
  通道带并行。
- Concat/Split（实机验证）：每个通道段一个 DPU 纯拷贝任务（BS/BN/EW
  bypass、ERDMA 禁用、MRDMA 读取），利用 C2=8 平面在通道轴连续的特性，
  按 `channel_offset*H*W*2` 字节偏移写入/读取；多段作为并行组分配到多核。
  要求各段通道数 `%8==0`、独立 `H`/`W` 各 ≤8192、总通道 `<=4096`。
- RK3588 FP16 Conv（实机验证）：支持 dense、depthwise 与 compact C=3，
  FP16 权重/特征与 FP32 bias，可选融合 SiLU；N 支持 4/8/16/32/64/80/128/256
  及 C=80 等输入（逻辑 C 非 8 倍数时 Feature 按 8 通道原子补齐）。权重按
  `N/16`（dense）、`C/32`（depthwise）和 tap 分块；dense 的 CBUF 至少预留
  一个 16 通道输出原子的完整 `C*K*K` 权重块所需 bank（且不少于 3 个），
  depthwise 预留 1 个；其余 bank 给特征 band，空间 band 划分固定使用最大
  band 的输入字节数计算 CBUF 划分，并在同一算子的所有 band 间共用。C 过大
  导致单任务放不下 kernel 行时（`conv2d_channel_plan` 仅在单块不可行时才要求
  分块；单块可行时即使 band 数大于 4 也保持单块，避免 Split+Add+SiLU 额外组），
  由库的 host-weight `Program::conv2d` 按
  `Architecture::conv2d_channel_plan` 划分为 128 通道块并在设备侧 Add 累加
  部分和（与厂商策略一致）；compact C3 输入与 MatMul B 打包缓冲尺寸由
  `Device` 的尺寸查询接口给出，yolo.cpp 后端不再包含 SoC 分支或布局公式。
  depthwise 在单 band 放不下时按 32/32/16 通道 tile 拆分，共用 band 计划；
  `C%32==24` 时尾部 24 通道组在权重中零填充为 32 通道，编码器把尾部 24 个
  输入通道复制到 32 通道临时特征（后 8 通道保持零）后按 32 通道 tile 计算，
  输出尾部写满 32 通道、多出的 8 通道落在 align32 的输出 padding 中；native
  bias 缓冲需覆盖 align32(C) 个 float，host-weight 接口自动补齐权重、bias
  和尾部输入副本。C=24/56/88/120 的回归测试已通过。
  输出平面按 8 通道 Feature 存储，要求输出 `H*W` 为 4 倍数（C3 还要求
  `W%8==0`）。C=80、C=128 等 `DATA_SIZE1` 高位按 `(C-1)&0x3f` 编码。
  多 band/tile 任务会进入并行组；融合 SiLU 时不再单独发 LUT loader 任务，
  而是在每个参与核的第一个卷积任务体最前面写入整张 LUT（两表 1026 项，
  先于卷积的 DPU 唤醒字），保证各核在执行 band 前完成装表；任务数少于
  核数时只在实际承载卷积的核上写入。并行组每次都会重新装载 LUT，不跨
  并行组/切片复用（其它 NPU 进程可能覆盖表；并发压力测试中跨切片复用会
  得到错误输出）。FP32→FP16 转换通常在组外执行；当输出
  元素数达到 204800 且输出通道为 8 的倍数时，转换按 8 通道带拆成最多 3 个
  并行任务（N=16/32 等高分辨率层也可拆成 2–3 个任务），较小输出保持单
  任务串行。若卷积任务数为参与核数的整数倍（单空间 band 的通道 tile、
  多个空间 band，或两者组合），每个卷积输出区域的转换任务会紧跟对应卷积
  任务放在同一个并行组里，由同一核心顺序执行，省去独立的转换切片与屏障；
  任务数不是核数整数倍时（如 2 band 在 3 核上），先插入最多核数-1 个极小
  的 scratch 拷贝填充任务，使后续转换按轮询仍落到生成该区域的同一核心。
  行 band 转换使用完整平面 stride，并把 RDMA 的 `0x504c`/`0x506c` notch
  设为 `2*full_plane - band_rows*W*16`，使输入平面步进保持完整的双平面
  步长；该行 band 路径要求 `W%4==0`。稠密卷积在
  `kernel>1`、`N>=128` 且
  空间 band 数为 1–2，或空间 band 数为 4 且不是 3 的倍数时（4 band 在
  三核上为 2/1/1，切成 3 个输出通道 tile 后共有 12 个任务，负载均衡），
  会把输出通道按 16 通道权重组分到最多 3 个均衡
  tile（权重、bias、FP32/FP16 输出指针按 `c0` 偏移），并按 band 轮转
  tile 顺序以改善 3 核轮询均衡；对 `kernel==1` 的 1×1 卷积，只有权重字节数
  大于输入特征字节数一半（`weight_bytes*2 > input_bytes`）时也做同样的三
  tile，以并行 attention QK 等权重主导层，避免 40×40 C128→N256 这类输入
  重复读取代价高的 1×1 层被拆通道；其他层保持单个输出通道 tile。对未做输出
  通道切分的 dense 非 compact 卷积，若原始规划只有 1 个 band 且 MACs
  ≥50M，或只有 2 个 band 且 MACs≥100M，会缩小 `cap_rows` 重新规划出 3 个
  均衡空间 band，让原本只使用 1–2 个核的大卷积用满三核；1-band 轻权重卷积
  在 25M MAC 以上、2-band 轻权重卷积在 10M MAC 以上按同样方式细分为 3 band
  （例如 80×80/40×40 的小权重 k3 层、C128→N256 40×40 1×1 以及 C128→N64/N80
  40×40 1×1），避免 256→256 1×1 这类权重带宽主导的层增加全部权重重复读取。
  若 CBUF 原本已规划出 4–14 个 band 且数量不是 3 的倍数、同时权重字节数
  不超过输入特征字节数一半，则搜索下一个 3 的倍数 band 数（最多 18 band）
  并采用恰好该数量的规划，以平衡三核任务数（例如 5→6、7→9、13→15）。
  搜索不到恰好目标 band 数时保持原规划不变。第 55 轮把输出通道 tile 的
  条件从 `bands<=2` 放宽到上述 4-band 情形：yolo26s 的 `7.Conv`（4 band，
  0.88–0.93→0.759 ms）与 `20.Conv`（4 band，0.45–0.50→0.448 ms）切片变快，
  其余切片不变；相对 round53 的带降温 3 轮正反配对中位数为 yolo26s
  1.016×/0.980×、yolov8s 1.004×/0.987×、yolo11n 1.009×/0.997×，约 0.5%～1.5%；
  7 模型 CPU 对比统计与 round53 完全一致。
- RK3588 多 band legacy SiLU 的分组转换（第 56 轮，实机验证）：未启用
  direct-offset 的 SiLU 卷积仍写 FP32 中间缓冲并追加 FP32→FP16 转换任务；
  当卷积有至少 8 个空间 band、单个输出通道 tile、无 residual、可并行且当前
  不在并行批次/并行组内时，把连续 band 均分给最多 3 个 Program 并行批次
  lane：每个 lane 顺序执行自己的卷积任务，最后只发**一个**覆盖该 lane 全部
  输出行的转换任务（而不是每个 band 一个）。yolo 的 640×640 C=3 stem 因此
  从 80 个任务（40 卷积 + 40 转换 + 2 填充）降到 43 个，layer 1 从 30 个
  任务降到 18 个；三个 lane 由 Program 的合并批次按链长分配到一个核，
  仍是一次提交一个切片。`batch_silu`（320×320×16→32 k3s2，15 band，
  3 lane）0/819200 mismatch，最大误差 0.00195；7 模型 CPU 对比统计与
  round55 完全一致。相对 round55 的带降温 3 轮配对：yolo26s 约
  1.007×/0.980×（快 1%～2%），yolo11n 约 0.986×/1.000×（基本持平）。
  阈值降到 4 band 的试验反而慢约 0.5%（小 batch 的屏障/合并开销大于少掉的
  转换任务），因此保留 8 band 门槛。
- RK3588 direct-offset SiLU（host-weight 卷积 API，实机验证）：对满足
  `silu=true`、无 residual、非 scaled 且 `conv2d_channel_plan` 不要求输入
  通道分块的卷积，`Conv2dAttrs::silu_direct_offset` 让卷积任务直接写 FP16
  `SiLU(x)+kSiluDirectOutputOffset`（当前 0.3125），不分配 FP32 中间缓冲，
  也不追加 FP32→FP16 转换任务。host API 在 bias 上加内部平移 100；编码器
  使用 `kSiluDirectLut`（LO 表存 `(SiLU+0.3125)*1024`，LE 表存 0.3125，
  `BN_MUL=1024`、`BN_ALU=-(100-8)*1024`、`OUT_CVT scale=1/MINUS_EXP=10`、
  LO 溢出斜率 1.0，输出范围约 ±64）。这样同时避开 LUT 在输入 0 的 LE/LO
  mux 故障和受符号输出在输出接近 0 时的固定尖峰：直接写有符号 SiLU 时，
  板端在输出接近 0 会出现固定 2^17 的尖峰，仅平移输入或仅给 OUT_CVT 加
  负 offset 都不能消除。dense direct 用 `DATA_FORMAT=0x48000005`（FP16 输出、
  FP32 处理）、`BS_OW_CFG=0x126`、surfaces=2；depthwise direct 必须用
  `DATA_FORMAT=0x48000002`（FP16 处理）配 `BS_OW_CFG=0x36e`、surfaces=4，
  因为 FP32 处理配 `0x36e` 时最后一个 32 通道 atom 的后 16 通道会漏写
  （C=64/256 实测）。消费者以 `Conv2dAttrs::input_offset=0.3125` 让 CNA 的
  `PAD_CON1`（0x1184）以该 FP16 值填充空间 padding（两个 16-bit lane 都写），
  并从自身 bias 减 `0.3125*sum(输入权重)`，使常数偏移补偿在边界也精确。
  yolo.cpp 通过通用的偏移传播规划启用 direct：张量标记为携带 +0.3125 后，
  该常量允许经 Split、输入一致的 Concat、仅一个输入带偏移的 Add，以及
  正值输入上的 MaxPool/最近邻 Upsample 传播；偏移最终由卷积消费者用 bias
  补偿和 `PAD_CON1` padding 抵消。非偏移保持算子（attention/MatMul/Softmax/
  Mul 等）强制标记 0；Add 的两个输入不能同时带偏移（会变成 2×offset，规划器
  直接拒绝）；每个小的 Add 约束分量求最优标记（当前各模型分量最多 5 个变量），
  以移除的转换元素数最大为目标。跳过量化、输入通道分块、fused add；compact
  C=3 stem 按预激活上界选择 LUT（≤126 用 Q9 mid，≤252 用 Q8 wide，见下条），
  layer 1 保持两段式。
  顶层 layer 输出（索引 >=2）以及满足上界的 compact C3 layer 0 也可以携带偏移，`get()`
  在外部读回（graph/layer 输出、--dump-node、--dump-layers）时统一减去 0.3125，
  因此读出仍为逻辑值；graph outputs 和 layer 1 强制保持普通值，因为 me=10 的
  direct LUT 输出在约 63.7（加 offset 前约 64）饱和，而宽 stem/layer 1 激活
  实测最高可达约 140/198（layer 2 以后在测试图上均低于 21）。启用数
  （producers/consumers）：
  best 48/59、yolo11n 64/82、yolo11s 64/82、yolo26n 71/94、yolo26s 71/94、
  yolov8n 49/60、yolov8s 49/60。`YOLO_RKNPU_DIRECT_SILU=0` 可整体关闭。
  direct 表的 LE 半区是常数 offset（mid/wide 同）；把 `LUT_LE_START/LE_END`
  设为 0 后，负索引走零斜率 underflow 并从 `LE[0]` 取常量值。第 65 轮又把
  direct 的 `LUT_INFO` index select 从 5 改为 6（表内 x 步长 1/16），LO 表只需
  写入偶数采样项 257 项（地址 0..256），并额外写物理末项 `LO[512]`（x=8 的
  溢出基准，select=6 时硬件仍从该地址读取溢出端点）；加上 `LE[0]` 共 259 项
  （原 515 项，再往前 1026 项），legacy 表仍写满两表。`raw_direct_offset_
  silu/mid/wide` 偏置扫描含 `-1000/-80` 和 8..300 溢出区，全部 0 mismatch。
  round77 起，独立（不在 Program 并行批次内）的并行卷积组结束后保留
  `core0_lut` 追踪：组首个任务按轮询必在 core0 且已装载该表，因此后续使用
  同一 LUT 的串行卷积可跳过重装；yolo 外层 lane 批次仍保守清除（组会被
  重排）。7 模型 CPU 统计不变；独立进程 4 轮×20 次重复配对 yolo26s 约
  1.012×–1.019×，yolo11n/yolo11s 在噪声内。
  7 模型 CPU 统计（rms/maxdiff）：best 0.00858/0.1024、yolo11n
  0.04816/1.049、yolo11s 0.01454/0.3251、yolo26n 0.03562/0.745、
  yolo26s 0.04437/0.961、yolov8n 0.01488/0.378、yolov8s 0.01431/0.5269；
  整体 rms 均值 0.02817→0.02578、最大误差 1.143→1.049，其中 yolo11n 和
  yolo26n 的 rms 略升、其余模型均下降。相对 round64 的带降温 5 轮配对时序
  在噪声内（约 ±1%）；收益主要是 LUT 写入再减半，且多数模型的对比误差下降。
  代价是零点附近 FP16 量化分辨率（约 2^-12）：7 模型 CPU 对比总体 rms 由
  0.02715 增至 0.02908，max diff 由 1.796 降至 1.247（best 0.175→0.113、
  yolo11n 0.327→1.247、yolo11s 0.950→0.497、yolo26n 0.805→0.810、
  yolo26s 1.796→1.143、yolov8n 0.252→0.383、yolov8s 0.264→0.627）；
  整体 rms 与单轮传播前的 0.02840 接近，最大误差下降，但 yolo11n 的量化代价
  更明显。配对基准（5 轮、正反顺序）：相对 round45 final 中位 1.046–1.086× /
  0.912–0.938×（再快约 5–9%）；相对 round42 final 累计 1.186–1.258× /
  0.783–0.856×（累计约 17–28%）。
- RK3588 宽范围 direct-offset SiLU LUT（`Conv2dAttrs::silu_direct_wide`，
  实机验证，round62 起用于上界在 (126,252] 的 compact C3 stem）：默认 `kSiluDirectLut` 用 Q10 表，
  输出范围约 ±64；把表改为 Q8（`kSiluDirectWideLut`，LO 存
  `(SiLU+0.3125)*256`），`OUT_CVT MINUS_EXP=8`、LO 溢出斜率 shift 改为 2
  （保持输出斜率 1.0），即可把 16-bit q 的输出上限扩到约 256。偏置
  `0..300` 的 `raw_direct_offset_wide` 用例为 0/256 mismatch，最大误差
  0.00098，偏置 300 时按预期饱和到 256。精度代价是输出量化步长从
  2^-10 量级变成 2^-8：只对 layer 1 启用时 7 模型 rms 均值从 0.02908
  升到 0.03561（yolo26s 0.049→0.079、yolo11s 0.017→0.023、yolo26n
  0.037→0.048、yolov8n 0.021→0.025；yolo11n/yolov8s/best 反而略好），
  作为常规 layer 2+ 路径只快约 1%～3% 且精度代价大，因此不普遍开启；
  round62 起仅对预激活上界在 (126,252] 的 compact C3 stem 使用（当前为
  yolo11s，实测 rms 0.01713→0.01748、maxdiff 0.4969→0.3855）。
- RK3588 中范围 direct-offset LUT（`Conv2dAttrs::silu_direct_mid`，Q9，
  第 60 轮，实机验证）：在默认 Q10（~64）与宽表 Q8（~256）之间增加 Q9 表
  `kSiluDirectMidLut`（LO 表存 `(SiLU+0.3125)*512`，LE 表存 `0.3125*512`，
  `OUT_CVT MINUS_EXP=9`，LO 溢出斜率 shift=1 即 `0x20`，输出上限约 128）。
  `raw_direct_offset_mid`（偏置 0..150，150 时按预期饱和到 128）为
  0/256 mismatch，最大误差 0.00098；`c3_direct_mid`（compact 64×64×3→16）
  为 0/65536 mismatch，最大误差 0.0029。host API 在 bias 上自动加内部平移；
  raw compact API 仍要求调用方加 `Device::conv_silu_bias_shift()`。
  yolo 对 compact C=3 stem（layer 0）是否启用 direct 以及选哪张表由**模型
  权重的最坏情况上界**决定：模型输入已归一化到 [0,1]，因此每个输出通道的
  预激活最大值不超过 `bias + sum(正的输入权重)`；全通道上界 ≤126 用 Q9
  mid（给约 128 上限留出 offset/舍入余量），≤252 用 Q8 wide（给约 256 上限
  留余量），否则保持两段式。实测上界：yolo11n 88.7、yolo26n 94.2、yolov8n
  72.3、yolov8s 124.8、best 104.3（Q9 mid）；yolo11s 231.2（Q8 wide）；
  yolo26s 653.1（round74 起用 Q6，见下条）。这是对任意合法归一化输入的保证，而不是按测试图
  或通道数挑选。12 张测试图上已启用模型 layer 0 实测最大分别为
  70.5/77.5/59.7/70.8/86.0（落入各自表范围）。启用后 7 模型统计
  （rms/maxdiff）：best 0.01148/0.1252、yolo11n 0.04781/1.08、
  yolo11s 0.01748/0.3855、yolo26n 0.03290/0.6747、yolo26s 0.04927/1.143、
  yolov8n 0.01914/0.4615、yolov8s 0.01914/0.8143；整体 rms 均值从 0.02908
  降到 0.02817。带降温 3 轮正反配对：yolo11n 1.037×/0.966×、yolo26n
  1.032×/0.977×、yolov8n 1.035×/0.965×、best 1.036×/0.961×、yolov8s
  1.028×/0.961×（相对 round59/round60），yolo11s 1.018×/0.970×（相对
  round61），约快 2%～4%；上界超过 252 的 yolo26s 不变。
- RK3588 Q6 direct-offset SiLU LUT（`Conv2dAttrs::silu_direct_q6`，round74，
  实机验证）：为最坏上界超过 Q8 范围（~256）的 compact stem 增加 Q6 表
  `kSiluDirectQ6Lut`（LO 存 `(SiLU+0.3125)*64`、LE 存 `0.3125*64=20`，
  `OUT_CVT MINUS_EXP=6`，LO 溢出斜率 shift=4 即 `0x80`，输出范围约 1024）。
  `raw_direct_offset_q6` 偏置扫描（-1000/-80 至 1000，含 0..300 溢出段）
  为 0/256 mismatch、最大误差 0。yolo 对 compact stem 的上界选择扩展为
  ≤126 Q9、≤252 Q8、≤1000 Q6，因此 yolo26s（上界 653.1）的 layer 0
  从两段式切换为 direct；`YOLO_RKNPU_DIRECT_Q6=0` 可回退。其他模型统计
  不变；yolo26s CPU compare 的 rms/maxdiff 从 0.04437/0.961 变为
  0.09349/2.551，这是 Q6 输出量化步长（约 2^-6）明显变粗的代价。作为实际
  任务侧的抽查，30 张真实图像上 Q6 与 legacy stem 的检测类别/数量全部一致，
  检测置信度最大差约 0.011、框坐标差约 0.1 px；30 张中有 8 张存在检测目标。
  独立进程 4 轮×20 次重复基准中 yolo26s 快约 1.041×（约 4%）。如果对
  特征图误差零容忍，可用上述环境变量回退到两段式。
- RK3588 compact C=3 direct-offset SiLU（`conv2d_compact_c3`，实机验证）：
- RK3588 compact C=3 direct-offset SiLU（`conv2d_compact_c3`，实机验证）：
  `encode_conv_compact_c3_public` 现在接受 `silu_direct_offset` /
  `silu_direct_mid` / `silu_direct_wide`，沿用 dense direct 的 DPU 格式与
  LUT 配置。原始
  compact API 直接接收已打包的 bias 缓冲，因此调用方需要先给 bias 加上
  `Device::conv_silu_bias_shift()`（RK3588 为 100）；该函数由 host-weight
  API 内部自动应用。`c3_direct_s2`（20×16×3→16 k3s2）与
  `c3_direct_banded`（64×64×3→16 k3）硬件测试均为 0 mismatch，最大误差
  约 0.0015。把该路径用于 yolo 的 layer 0（compact C3 stem）时，相对
  round53 配对基准 yolo11n 约 1.042×/0.970×、yolo26s 约 1.015×/0.968×
  （约 2%～4%），但 yolo26s 的 rms 从 0.049 升到 0.0758、max diff
  从 1.143 升到 1.707（layer 0 有 293 个激活超过 64 被窄表饱和；改用宽表
  后 rms 仍为 0.0755，说明主要是直接写 FP16+offset 的量化代价），
  yolo11n 的 rms 反而略降到 0.0455；因跨模型精度代价不一致，最初未启用，
  round60 起改为按上面的最坏情况上界选择 mid/wide 表后启用。
- RK3588 fused conv residual Add（`Program::conv2d_add`，实机验证）：dense
  卷积（groups=1，C=8 或 C%16==0，N%8==0，不走输入通道分块，且不是
  direct-offset SiLU）可把残差 Add 融合进卷积提交。这不是硬件 EW 融合：
  legacy SiLU 卷积仍写 FP32 中间缓冲，FP32→FP16 转换写入私有 FP16 缓冲，
  然后按 band/tile 追加 EW Add 任务（每个 band/tile 一个任务覆盖其全部
  8 通道平面，使用完整平面步长和 A/B notch；不再为每个 8 通道组单独发
  任务）；无 SiLU 卷积则写私有 FP16 缓冲后同样追加 EW Add。Add 与 conv
  同属一个并行组，pad 任务把每个核的 conv→convert→add 链对齐（与
  conv→convert 的 pad 规则相同）；输出通道 tile 大小不一致时用 pad 补
  齐轮次。形状不满足并行融合条件时退化为 conv/convert 后的全特征 EW
  Add，语义不变。每个 band 一个 Add 使宽输出任务数大幅减少（yolo26s
  的 512 通道 SPPF.cv2 从 198 个任务降到 9 个）。`Program::conv2d_add`
  输出与独立 conv+Add 参考在 serial/parallel、SiLU/no-SiLU、48/48/32
  不均分输出 tile 用例上 max diff 0。yolo.cpp 只在基线 direct-offset
  未选中该卷积时融合，并把 fused Conv 视为 legacy 消费者（仍补偿输入
  偏移），fused Add 作为普通 Add 参与偏移标记传播；`YOLO_RKNPU_FUSE_ADD=0`
  可关闭。7 模型融合开/关的 CPU 对比统计完全一致，融合的 Add 数：best 6、
  yolo11n 13、yolo11s 13、yolo26n 18、yolo26s 18、yolov8n 6、yolov8s 6。
  5 轮带降温配对基准（每模型 10 s 间隔并监控温度，温度约 40–48°C；相对
  round46 final）：best 1.022×/0.963×、yolo11n 1.019×/0.991×、
  yolo11s 1.037×/0.973×、yolo26n 1.013×/1.002×、yolo26s 1.023×/0.986×、
  yolov8n 1.014×/0.968×、yolov8s 1.024×/0.974×，约 1–3% 的稳定收益
  （正序全部为正，反向多数确认更快；早期未降温的 3 轮测量噪声较大）。
  9 轮带降温抽测 best/yolo11n/yolo26s/yolov8s 也一致为正
  （1.032/0.985、1.012/1.006、1.020/0.981、1.024/0.989）。
- RK3588 MaxPool（PPU）与最近邻 2× Upsample（DPU unpooling）（实机验证）：
  MaxPool 支持带 padding 的 k3/k5 等形状，W=20 的 5×5 s1 p2 会拆成两个
  strip 并带 notch；Upsample 支持 `[C][H][W]` 的多通道形状。Upsample 按
  8 通道组生成独立 DPU 任务；当组数大于 1 且 PPU 边界允许时，这些任务
  进入同一个并行组分配到多核。
- RK3588 SPPF MaxPool 链（yolo.cpp，round69）：SPPF 的三次连续 5×5
  stride-1 pad-2 MaxPool 按最大池化的结合律等价于 5×5、9×9、13×13 三个
  零填充窗口。yolo.cpp 对同形状的三连 MaxPool 链只启用 C≥256 的 SPPF：
  一条 lane 计算 `y1=pool5(x)`、`y2=pool5(y1)`；另一条 lane 由输入直接
  计算 `y3=pool13(x)=pool6(pool8(x))`（`pool8` 用上下/左右 3、4 的非对称
  填充保持尺寸，`pool6` 用 3、2 的填充），两条 lane 合并到一个并行批次。
  每条 lane 末尾加一个 8×1×4 的极小 EW Add 尾任务，避免合并切片以 PPU
  结尾而触发清理复位。C=128 的模型实测无收益，保持原三级链；
  `YOLO_RKNPU_FUSE_MAXPOOL=0` 可关闭。7 模型 CPU 对比统计与 round67
  完全一致；C=256 的 yolo11s/yolo26s/yolov8s 在两组 5 轮带降温正反配对
  中总体约快 0.2%～0.4%。本轮新增 `plan_maxpool_chain`/
  `lower_maxpool_chain`，并保留等价的逐节点 MaxPool 回退路径。
- RK3588 Sigmoid/SiLU/ReLU（实机验证）：Sigmoid 使用 LUT loader + DPU
  LUT 任务；SiLU 由 Sigmoid + 逐元素 Mul 组合，或卷积融合路径中的
  LUT loader + FP32 中间缓冲 + FP32→FP16 convert（host-weight 卷积也可用
  上文的 direct-offset SiLU）。Exp 使用同一 LUT
  loader/DPU 任务和 Q15 Exp 表，供 Softmax 使用。独立的 Sigmoid/Exp
  激活在元素数 ≥204800、`C%8==0`、可用核数 ≥2 且不在已有并行组内时，
  按 8 通道带拆成最多 3 个任务，所有参与核的 LUT loader 排在组最前面，
  随后各带任务轮询分配到核；较小激活保持单任务串行。独立 SiLU 在满足同样
  大小门槛、`C%16==0` 且可用核数为 2–3 时，还会按核数拆成相同的通道带，
  先把所有 Sigmoid 带任务、再把所有 Mul 带任务放进同一个并行组；轮询分配
  使每个核依次执行自己的 Sigmoid 带与 Mul 带，省去两次提交之间的屏障。
  不满足条件时回退为 Sigmoid + 逐元素 Mul 两条路径。
- RK3588 逐元素 Div 与 per-channel 广播（实机验证）：Div 使用
  `EW_CFG=0x8303c0`、`DATA_FORMAT=0x48000002`、ERDMA feature `0x17841`
  和 `DPU 4084=1`；per-channel 广播通过 ERDMA data_mode=0
  （`RDMA 5034=8`、`EW_SURF_STRIDE=16`）实现 Add/Mul/Div/Max，EW_CFG
  清除 multi-pixel 位。广播 Sub 仍保持 `Unsupported`。
- RK3588 Softmax（实机验证）：`[C][H][1]`（H%4==0）使用 chained PPU
  MaxPool（中间高度可为任意值，RK3588 PPU 通过显式 surface stride Address，
  无需 4 像素对齐；H 维可重排为 H'×W' 二维网格，W'≤32 且能减少级数时用 8×8
  二维 MaxPool，例如 H=400 取 20×20 只需 2 级、H=12/16/20 只需 1 级；否则
  回退到 8×1 一维链）、广播 Add/Mul、Exp2 LUT、depthwise 5×5 行求和以及
  广播 Div；行 max 链最终 H=1 时 Feature 已是紧凑 `[C]` 向量，无需额外
  row gather；行求和同样可把 H 重排为 H'×W'，用全 1 的 5×5 深度卷积做二维
  归约（H=400 取 20×20：20×20→4×4→2×2 共 2 级；H=12/16/20 只需 1 级），
  最终 2×2 输出的像素 0 保存总和，再通过 RDMA surface-notch 收集为紧凑 `[C]`
  向量；找不到有效二维分解或核数不足时回退到中心列 5×5 的一维链（H=400 为
  4 级）。Exp2 LUT 由抓取的 Q15 Exp 表按节点平方生成 `exp(2*u)`（与 RK3566
  exp2_lut 逐项误差至多 1 个 Q15 值），直接得到 `exp(scale*(x-max))`，删除
  原先的全张量平方 Mul。`scale/2` 因子折入 Exp2 LUT 的 BN 索引乘数
  （`DPU 0x4068` 高 16 位，默认 `fp16(2596)`；改为 `fp16(2596*scale/2)`，由
  `ActivationJob::lut_bn_mul` 传入），因此不再产生 `scale/2` 全张量 Mul 阶段；
  该乘数不是正有限 FP16 时回退到原 Mul。Softmax 的 Exp2 输入恒为 `x-max <= 0`，
  但 `x-max` 恰为 +0 的元素会走 LO 边界，因此 round71 把 Exp2 LUT loader 改为
  写完整 LE 表并只写 `LO[0]` 一项（共 514 项，原 1026 项）；数值与完整双表
  逐位一致，loader 寄存器写减半。`C=400,H=400,scale=0.176777` 三核路径最大误差约
  1.4e-5（scale=2 约 9.8e-5），2 核/串行回退约 1.1e-4；
  H=4/8/12/20 也通过。特征布局只依赖 H*W，因此 shift Add、可选 scale Mul、
  Exp2 LUT 和 Div 等整行 EW/LUT 任务改用 H=1,W=h 的宽行几何（物理内存与
  [C][h] 相同），DPU 每条线处理 h 个像素而不是 h 条单像素线；max/行求和
  归约仍使用各自的 PPU/depthwise 几何。`C=400,H=400` 实机数值不变，配对
  测量 attention 模型提升约 2%～5%。C>=96 且 H>=16 时，广播 Add/Mul、Exp2 和 Div 等全量阶段把通道拆成
  最多 3 个 C2=8 对齐的带，逐阶段放入并行组；Exp2 的 loader 仍排在所有激活
  任务之前。在有效的三核融合路径上，整个 head 合并为一个并行组：每核按通道
  带依次执行 PPU max 链（按“阶段优先、通道带次之”排列）、负 max、shift
  Add、LUT loader、Exp2 activation、行求和 depthwise 各级、
  row gather 和 Div，各阶段之间不插入组屏障；切片末尾是 DPU Div，因此不触发
  PPU 复位。核数不足或带内会拆任务时，行 max 与 Exp2 仍使用原有的串行/独立
  并行组路径，行求和回退为整 C 串行，Div 仍按通道带并行。原 3×3（6 stage）
  版本的 depthwise 行求和与最终 Div 同核链方案实测因任务过多而回退；当前
  5×5 二维行求和（H=400 为 2 级）在每条带的 depthwise 阶段保持单任务时，同样
  按同一并行组执行。
- RK3588 高性能 Softmax 快速路径（`Program::softmax(..., fuse_exp_shift=true)`，实机验证）：
  面向 attention 的融合路径，把行 max 平移融合进 Exp2 LUT 的 BN 阶段。PPU 行
  max 以 FP16 特征直接送入偏置生成任务；该任务只用 DPU BN 级，把 max 乘以
  `-K` 并加 `-128`，以紧凑 FP32 `[C]` 输出（FP32 输出格式、C2=4、size_e=1、
  `SURFACE_ADD=2×plane`，无 LUT 表加载）。`K` 是 Exp2 的 BN 索引乘数；BN
  乘法在 FP32 中完成，不依赖线性表范围；`-128` 是索引域安全裕量。该偏置经
  BN 的 NRDMA 逐通道 FP32 操作数（`BN_CFG=0x20140`、`NRDMA_DATA_USE=1`）
  加到 Exp2 索引域，Exp2 LUT 直接算 `exp(scale*(x-max))`，删除原先的 shift
  Add 全张量 pass；Exp2 表加载内联到 Exp2 激活任务，避免额外 loader 任务。
  偏置直接读 PPU max，不再需要额外的 negmax EW Sub：原来的 max→negmax→bias
  链缩为 max→bias，整个 head 的融合组任务数由 27 降到 24，两个 `[C]` 向量
  缓冲也减为一个。max 组的 PPU task 带 driver reset 标志，但它们后面还有
  bias/Exp/sum/Div，组切片的末尾是 Div 而不是 PPU，所以融合组可以保持打开
  直到 fused sum，无需中间屏障；仅当 3 核融合、`C>=96`、`H>=16`、三个
  channel band、max 计划带 padding、Exp2 BN 乘数可用且调用方显式传入
  `fuse_exp_shift=true` 时启用。通用 `Program::softmax` 默认 false，仍走
  原路径。`C=400,H=400` 三核实测最大误差：scale=0.176777 约 3.86e-6（原
  1.43e-5），scale=2 约 2.25e-5（原 9.83e-5），2 核/非融合回退约 1.14e-4；
  C=96/256/368/400/416/800/1600 与 H=16/20/64/400 均为 0 mismatch。独立
  3 核 softmax（K=8 批提交）最小提交时延约从 1.22 ms 降到 1.03 ms（约
  1.19×）；端到端受 NPU 时钟/温度影响，当前 BN-only 版本与上一版线性表
  偏置直接 A/B 的中位/平均加速比多在 0.99~1.01×；对 round77 RKNPU 基线的
  10 轮配对中 attention 模型为 yolo11n 0.981/0.992×、yolo11s 1.006/1.012×、
  yolo26n 0.996/0.996×、yolo26s 0.999/1.004×。即 operator 级 softmax 有
  稳定约 19% 加速，但 attention 在端到端中的占比使模型级收益落在测量噪声
  范围内。去掉 negmax EW 任务后与提交 303bf5f 做了 8 轮配对（A=旧/B=新，
  中位/平均）：yolo11n 1.007/1.034×、yolo11s 1.007/1.017×、yolo26n
  1.001/0.999×、yolo26s 0.995/1.007×，端到端没有退化且部分模型略快。
  30 张真实图像检测类别和数量与 round77 基线全部一致，最大置信度差约 0.0025。
  三核通道分带仍会避开 `ct % 32 == 24` 的深度卷积分块（C=256 取
  96/80/80，C=368 取 128/128/112，C=400 的 136/136/128 不变）。该余数的
  depthwise 权重读取问题本轮已在 conv 中修复（见上），但补齐到 32 通道的
  尾部任务需要额外的输入复制串行任务，会打断融合 softmax 的每 band 单链
  并行组；实测均衡分带 C=256（88/88/80）约比避开余数慢 3×，C=368 也明显
  变慢，因此 softmax 侧保留规避分带作为快速路径。
- RK3588 attention head 合并与数据搬运评估（本轮实机，未改 yolo.cpp）：
  - head 合并：用独立探针对比每个 head 各调一次 softmax（3 核批提交）与合并
    为一次 `C=nh*T` softmax。`nh=2`（`C=800`）只快约 1.5%；`nh=4`
    （`C=1600`）时每 band 通道数约 528，超过 `sum_plan_feasible` 的行数上限，
    `fused_sum` 失效并落入非融合求和路径，反而约为 0.57×。因此没有把 yolo
    attention 重构为 head 合并。
  - 用临时 slice 计时（`AXR_SLICE_TRACE`，已移除）分析 yolo26s 每个 attention
    块（4 head）：softmax 融合组约 0.50 ms；probs 转置由 F2N（约 0.35 ms，
    与 V 的 B 打包合并）和每 head 50 条 DPU 转置任务（约 0.56 ms）组成，
    合计约 0.9 ms；PV 1×1 conv 约 0.16 ms。probs 转置是最大单项。对比旧的
    F2N+B 打包+identity MatMul 转置路径：yolo11n 现有 fast path 配对中位约快
    1.5%，yolo26s 基本持平（0.998×中位/1.007×平均），因此保留现有 fast path。
  - 本轮进一步评估了把 softmax 末尾 Div 融合进 HCT 转置的缩放：在
    `[0,2,3,1]`/`TP_ORG_EN` 转置任务中启用 DPU EW 乘法，并用 ERDMA 广播逐
    query 缩放向量。实测该转置写回器与 EW 的 FP32 处理不兼容：
    `DATA_FORMAT=0x24000001`（16-bit lane）时非零 normal 输出 NaN（零仍为 0）；
    `DATA_FORMAT=0x48000002` 加 `OUT_CVT_SCALE=0x10001` 等组合只能得到错误的
    FP16 输出或 inf，未找到可用的寄存器组合，因此该融合未采用。F2N 的 normal
    写回器虽与 EW 兼容，但其 DPU 通道轴是 key×C2、query 组在 H 维，无法在不
    按组复制放大向量的情况下按 query 缩放。另一思路是把除延迟到 PV 输出之后
    （需要按 H 广播或构造除数张量），当前未实现。调试提示：用
    `err > maxerr` 比较会漏掉 NaN（NaN 比较为 false），验证时必须显式
    `std::isnan` 检查；此前的自定义 HCT 探针因此一度误报为通过。
  - 跨 head 列拼接转置评估：把多个 head 的 probs 沿 query 维拼成一个
    `[C=nh*T][H=T]` Feature 后做一次转置（C=800/1600），F2N/HCT 任务数
    降到 1/4、单任务数据量增到 4×；与每个 head 分别转置（外层并行批次合并）
    相比，实测 C=800 两 head 慢约 3.3%（1.132→1.170 ms），C=1600 四 head
    慢约 2.7%（1.973→2.025 ms），因此不采用。C>1024 的临时放宽已回退，
    仓库保持 C<=1024 的 transpose 限制。
  - 跨 head 合并 identity MatMul 转置（已实现）：新增
    `Program::transpose_feature_concat(inputs, output)`，把多个独立
    `[C][H][W]` Feature（T=H*W）的转置放进同一个
    `[count*stride][C][1]` Feature，每个 head 占 `stride>=T` 个通道；
    attention 取 `stride=align32(T)` 以保留 PV 1x1 conv 所需的 32 对齐 K
    零填充。RK3588 路径对每个 head 做 F2N（normal 按 head 分块，每块
    `stride` 行，尾部 padding 行保持零），合并后只做一次 B 打包和一次
    native-A identity MatMul（identity A 只读一次）；其他架构或形状
    不满足时回退为逐 head `transpose_feature` 写入输出通道切片。
    `Device::supports_feature_transpose_concat()` 暴露能力查询，yolo.cpp
    attention 仅在支持且 `T<=1024`、`T%16==0`、`nh*stride<=8192` 时使用，
    否则保留原来的 q lane 逐 head 转置。交替 A/B 实测（C=T=400，
    stride=416，3 核）：4 head 时逐 head fast 中位约 1.01–1.04 ms，合并
    路径约 0.95–0.97 ms，配对中位约快 4–6%；2 head 同样约快 4–6%。
    30 张图端到端配对基准（旧/新 yolo 链接同一 AXRKNPU）差异在 ±1% 噪声内，
    检测类别与数量不变。与改动前基线相比框坐标逐位相同、匹配 IoU 为 1；
    与更早 round77 基线相比最大框坐标偏差约 0.97 px（归一化约 0.11%），
    最小匹配 IoU 0.981、平均 ≥0.999，置信度最大差约 0.0021。新增 RK3588
    回归用例覆盖 4/2/1 head、padding/non-padding 以及 C=T=64/400 形状。
  - 合并转置分阶段与后续否决方案（本轮进一步实测）：C=T=400、stride=416、
    4 head 下合并转置合计中位约 0.945 ms，其中 F2N 约 0.382 ms、B 打包约
    0.214 ms、identity MatMul 约 0.348 ms。尝试把 native-A identity 的 A
    预留从 4 个 CBUF bank 提高到 6 个以把 M tile 从 3 降到 2，结果 native-A
    在只剩 2 个权重 bank 时输出错误（流式 B 读取约需 4 个权重 bank）；
    normal-A identity 用 6 个数据/2 个权重 bank 数值正确但整体约 1.30 ms，
    明显更慢，故保留 4-bank native-A 计划。去掉每 head 的 16 通道 stride
    padding（stride=400）只让整个合并转置快 1.3–2.2%，不采用。F2N 的 chunk
    数在交替 A/B 下 3 个最优（2 个/1 个更慢）。在 F2N lane 内追加 per-head
    B 打包与合并打包耗时相同（±0.3%），保留合并打包。DPU LUT 在同一 core
    的后续任务间确实保持（串行探针验证），但 12 个 band 任务重复写 LUT
    prelude 的总成本仅约 0.015 ms，跨任务共享不值得复杂化。B 广播/EW 操作数
    必须是紧凑 [C] 向量，无法直接从 4 像素求和外 feature 读取第 0 行，行
    gather 不能省。V 转置跨 head 合并只快约 1%。B/EW 融合逐 query 缩放仍受
    DPU 通道轴限制（8 个 query lane 在通道轴、32 个 query 分布在宽度轴）。
  - attention PE 按 head 拆分（yolo.cpp 实现）：attention 的 position-
    encoding 是 3×3 depthwise conv（C=nh*hd，hd=64）；原来先把各 head 的 V
    通道 concat 成 vflat 再做一次 C=nh*hd 卷积。新路径在 PE 只消费 vflat、
    为普通 depthwise 且 hd%32==0 等条件满足时，不再做 concat，每个 head 在
    V 通道视图上做一次 C=hd 的 depthwise conv，并在第一批中作为独立 lane
    与 q/v lane 并行；vflat 节点改为由各 head 的 V 视图组成的 Pieces，保持
    get/--dump-node 可读。算子探针（3 核，仅 PE 部分）：nh=4 从
    concat+PE 0.111 ms 降到按 head PE 0.049 ms（约 2.3×），nh=2 从
    0.160 ms 降到 0.078 ms（约 2.05×）。30 张图检测的框坐标与改动前基线
    完全一致（差 0、匹配 IoU 1）。6 轮配对噪声较大；12 轮端到端配对
    （A=改动前、B=新，>1 为更快）为 yolo11n 1.000/1.002×、yolo11s
    1.008/1.019×、yolo26n 1.061/1.086×、yolo26s 1.006/1.024×（中位/平均）。
    若把 per-head PE 追加在 v lane 末尾会退化（yolo11n 约 0.97×），因此
    必须作为独立 lane 放在第一批开头。
- RK3588 Feature↔normal / transpose / MatMul B 打包（实机验证）：
  feature_to_normal 和 normal_to_feature 在硬件转置任务可用时使用
  DPU-only task（perm `[0,1,3,2]`：Feature `[C][T]` 视为 C=8、H=C/8、W=T，
  normal 反向视为 H=T、W=C/8，RDMA 跨步读后交换 H/W）。F2N 在 C/8≥3 且数据量
  ≥128KB 时按通道组拆成最多 3 个并行任务，每任务写完整行步长下的列子区间；
  其余仍单任务。关键寄存器
  `DATA_FORMAT=0x24000001`、`BS_OW_CFG=0x2`、`RDMA_SRC_DMA_CFG=(W-1)<<19`、
  `RDMA_SURF_NOTCH=-16W(H-1)`、`WDMA_SIZE_0=(W-1)<<16|(8W-1)`、
  `WDMA_SIZE_1=H-1`、`DST_SURF_STRIDE=SURFACE_ADD=2*row_stride`，默认 16H，
  行 padding 时 gap 不被写入）。字段上限为 H≤512、W≤1024：F2N 的
  C=8,H=C/8,W=T 在 T≤1024 时单任务、T>1024 回退到每 token 一个
  surface-notch gather；N2F 的 H=T,W=C/8 在 T≤512 时单任务、否则回退到每
  8 通道组一个 line-notch 任务（实测 T=8192 的 N2F 回退超时，大 T N2F 仍受
  原实现限制）。C=32/64/400、T=400 及 transpose 内部 padded 行
  (C=400,stride=416) 均 0 mismatch。
  transpose_feature 有两种快路径：C≥256 且 C/T 均为 8 的倍数时，F2N 写连续
  [T][C] normal，再按每 8 个输出通道组发一个 DPU-only perm `[0,2,3,1]`
  任务（C=H=8，`TP_ORG_EN` 写回器把 lane 写到 `DST_SURF_STRIDE=16` 的输出
  平面），直接得到 feature `[T][C]`；否则走 F2N→B 打包→native-A identity
  MatMul 路径。后者的内部 F2N 把 normal 行步长补齐到 32 的倍数（多出的列
  保持零），内部 B 打包直接按补齐后的 K 打包，因此只剩完整 16×32 块，不再
  产生逐行 K 尾小拷贝。
  B 打包按 16×32 块用 line notch 搬运（K 尾块逐行写有效前缀并清零块）；完整
  16 行 N 组在同一 32 元素 K 组下由一条 DPU-only task 批量写入（源行用 line
  notch 跨行读取，输出 8 通道 surface 按 `kgroups*1024` 字节步进，即
  `SURFACE_ADD=DST_SURF_STRIDE=kgroups*1024`），因此 N=400,K=416 的 probs
  transpose B 打包由每 head 325 条任务降为 13 条；只覆盖完整行组，尾部不足
  16 行的 N 组仍用单块任务。当只有一个 32 元素 K 组（K=32）时 native 布局
  与普通 `[N][32]` 行主序一致，有效行改用最多两条连续 DPU 拷贝搬运。
  `Program::pack_matmul_b_transposed`
  新增可选参数 `destination_zero_filled`：调用方保证目标缓冲区补零区域已为
  零（例如设备新分配缓冲）时跳过补零任务；`feature_transpose` 的内部打包
  使用该路径。目标已清零时不再有补零前缀，元素数≥20000 的打包（如
  attention 的 64×400 与 400×64）数据拷贝进入并行组，更小的 400×32 打包
  保持串行；未声明已清零的打包仍按 `N*K>=65536` 进入并行组。MatMul 现
  支持 native-A `K%16`（权重补零）与 `N%8`（输出尾部利用 feature 32 通道
  padding）；normal A 仍需 K%32。
  yolo.cpp 的 attention 在 `kd=32` 时把 `qT` 的 `feature_to_normal` 直接写入
  按 B 尺寸分配（并已清零）的缓冲，省去 qB 打包及其串行切片；v 方向先把
  K 补齐到 32 的倍数（多出的通道为零，来自 transpose 的零 N 尾），再打包
  成纯 16×32 完整块，避免逐行 16 元素 K 尾拷贝。
  `400×32×400` 与 `400×400×64` 实机 0 mismatch。
- RK3588 并行批次（`Program::begin_parallel_batch`/`begin_batch_lane`/
  `end_batch_lane`/`end_parallel_batch`，实机验证）：一个 `Program` 内可声明
  多条互相独立的 lane，`submit()` 按序号合并各 lane 的调度切片：把该序号上
  各 lane 的每核任务链作为一个独立链，从长到短贪心分配到当前负载最小的核
  （最多硬件核数；单核串行 lane 因此能分散到不同核；各链内部顺序与 LUT
  重载不变），合并切片末尾只做一个屏障。round67 起支持任务代价提示：conv
  任务记录输入+权重+输出字节估计，合并切片内所有任务都带代价时按链的总
  代价做 LPT，否则整体退回按任务数分配（因此 attention 等混合批次仍保持
  原有行为）。切片数量不同的 lane 在较短 lane 耗尽后自然退出；切片末尾是
  需要驱动复位的 PPU 任务时不合并；少于两条非空 lane 的批次按常规提交。
  7 模型 CPU 统计与 round65 完全一致；带降温 3 轮正反配对（相对 round65）：
  yolo11n 1.034×/0.984×、yolo26s 1.016×/0.986×、yolo11s 1.016×/0.985×，
  约快 1.5%～3%。
  `begin_batch_lane`/`end_parallel_batch` 会清除 `core0_lut` 跟踪，保证合并
  重排后后续串行 LUT 用户重新装表。yolo.cpp 的 attention 把每个 head 的 q
  分支（qT、QK、softmax、probsT）和 v 分支（vT、vF2N、vPack）拆成独立
  lane，同一 head 的 q/v 与各 head 的同序号切片合并，PV 卷积再由第二个批次
  跨 head 合并，因此 attention 每块的切片数从 11 降到 5–7（attention 不使用
  融合 SiLU，LUT 状态无影响）；v_flat concat 也作为一条 lane 并入第一个
  批次，不再单独占一个切片；depthwise 的 position-encoding `pe` 卷积只读
  vflat，附加在该 lane 的 concat 之后执行（round57/63），其输出再按 head
  切成通道视图，作为每个 head 的 PV 卷积的 residual 由 `conv2d_add` 在 PV
  批次内加入，因此 `attn.add` 节点不再单独成片、也省掉一次屏障；若 PV 不走
  1x1 conv 路径或未找到该 Add，则在批次后用普通 EW Add 补上，语义不变。
  7 模型 CPU 对比统计仍与 round62 完全一致；带降温 3 轮正反配对（相对
  round62）：yolo26s 1.021×/0.983×（约 2%，两个 attention 块），yolo11n
  约 1.011×/1.001×（约 0.5%），yolo11s 约 1.003×/0.996×（小幅）；无
  attention 的 yolov8 系列不变。C2PSA.chunk 等 16 通道对齐的通道 Split 改为
  零拷贝视图，不发射拷贝任务。detect head 的三个尺度分支按卷积 run 自动
  识别为 lane，并在每个 run 内按数据依赖拆出互不依赖的连续子链（如一个
  尺度内的 cv2/cv3 分支）作为独立 lane，跨尺度的同序号切片合并，夹在 run
  之间的节点（如 Concat）延后发射；只对含多个 run 的簇启用子链拆分，避免
  打断单核串行长链。yolo11n 的切片数累计从 84 降到 58，yolo26s 从 184 降到
  98（round52 的 split 视图与 v_flat 入批再降 2/3 个切片）；7 个模型的 CPU
  对比统计和输出行与改动前完全一致。带降温 3 轮正反
  配对（相对 round50；正序 A=round50/B=round51，>1 为 round51 快；反序
  相反）：yolo11n 1.027×/0.953×、yolo26s 1.043×/0.980×、yolov8s
  1.018×/0.982×、best 1.018×/0.987×、yolo11s 1.022×/0.981×、yolo26n
  1.062×/0.962×、yolov8n 1.020×/0.987×，约 2%～6% 的收益（yolo26n 最
  明显）。round52（LPT 链均衡、融合残差 Add 每 region 单任务与上述 yolo
  切片优化）3 轮正反配对（相对 round51；正序 A=round51/B=round52，>1 为
  round52 快）：yolo11n 1.025×/0.963×、yolo26s 1.012×/0.990×、yolov8s
  0.999×/1.007×、best 0.994×/1.011×、yolo11s 1.009×/0.999×、yolo26n
  1.041×/0.980×、yolov8n 1.010×/1.012×，整体约 0～4%（yolo11n/yolo26n
  较明显），yolov8s/best 在噪声内。基准每模型 10 s 间隔并监控温度（约
  38–44°C）。direct-offset SiLU
  卷积（无 FP32 中间缓冲）在 PPU 之后
  被阻塞时也通过 `lut_scratch` 插入一个微型 DPU copy 桥接任务，使其
  task_count≥2 的并行计划不再退化为串行（SPPF.cv2 512→256 1×1）。
- 提交侧缓存：`Program::submit` 在命令/描述符缓存命中（同一 Program、
  generation 未变）时跳过每片的任务描述符重写与 mem-sync，只保留 submit
  ioctl；yolo 每帧 58（yolo11n）/98（yolo26s）个切片因此少掉同样次数的
  descriptor 写入和同步 ioctl。7 模型 CPU 对比统计不变（best 0.01186/0.1133；
  yolo11n 0.05044/1.247；yolo11s 0.01713/0.4969；yolo26n 0.03712/0.8095；
  yolo26s 0.04927/1.143；yolov8n 0.02063/0.3834；yolov8s 0.01711/0.6268）。
  带降温 3 轮正反配对（相对 round52；正序 A=round52/B=round53，>1 为
  round53 快）：yolo11n 1.014×/0.989×、yolo26s 1.000×/0.972×、yolov8s
  1.013×/0.990×，约 1%～2%。全量 ctest 37/37（77.3 s），yolo ctest 5/5
  （0.42 s）。
- 提交计划缓存（第 59 轮）：`Program::submit` 按 generation 缓存由有序任务
  切分出的 `JobSlice`、各核区间、`core_mask`、每片链尾标记和布局
  （`chunk_offsets`、命令字节数）。generation 未变时（同一 Program 重复提交，
  yolo 每帧调用一次）不再重扫全部任务/并行组/批次合并，也不再为每片分配
  临时向量；只有 append/clear/core_limit 改变 generation 时才重建。命令与
  描述符缓冲仍复用 round53 的缓存路径。7 模型 CPU 对比统计不变；相对
  round57 的带降温 3 轮正反配对：yolo11n 1.009×/0.964×、yolo26s
  1.025×/1.000×（约 1%～3%）；AXRKNPU ctest 37/37（79.1 s），yolo ctest 5/5。
- 通道原子写越界修复：卷积任务会写入对齐后的完整通道原子（dense 16、
  depthwise 32；例如 depthwise C=80 的 16 通道尾 tile 实际写 32 通道）。
  `Device::create_feature_tensor` 因此在逻辑字节数之外预留到 32 通道对齐
  的尾部空间，conv 的 SiLU FP32 中间缓冲按对齐通道数分配，并在编码时
  检查非 SiLU 输出缓冲是否具备该尾部空间。

当前 RK3588 仍为 `Unsupported` 的路径：per-channel 广播 Sub、normal-A 非
32 倍数 K、Softmax 的 H 非 4 倍数等少数边界。attention 所需的 QK^T、
scale、Softmax、PV、layout 变换和 B 打包均已可在 NPU 上执行；MatMul 的
M tile、concat/split 的通道段可按 1/2/3 核并行。

### 1.1 卷积寄存器实现要点（抓包核对）

- dense 输出原子宽 16，depthwise 为 32：`CORE 3018`、`DPU 4058`、
  `RDMA 5014` 使用 `align_atom(N)-1`；`DPU 403c` 为
  `((N-1)<<16)|(align_atom(N)-1)`；`CNA 1024` 高位为 `(C-1)&0x3f`、低位为
  对齐后的 C。dense 权重布局为 `[N/16][C/32][tap][nchunk][cchunk]`，
  depthwise 为 `[C/32][tap][cchunk]`（`C%32==24` 时尾组 `cchunk=32` 零填充），
  C3 为 `[N/16][tap][nchunk][8]`。
- bias 走 RDMA：`DPU 4040=0x20150`、`DPU_RDMA 501c=2`、`5020=bias_addr`，
  `5044` dense 为 `0x17850`、depthwise 为 `0x17856`。
- 融合 SiLU 的任务顺序：首层卷积任务体最前面写入整张 LUT（2×513 项）→
  该 band 的卷积寄存器 → 一个 FP32→FP16 convert（69 words）。不再单独
  发 1097-word 的 LUT loader 任务。DPU/RDMA 的唤醒字 `4004`/`5004`
  必须紧邻在卷积寄存器之前（顺序错误会挂起），`job_flags=1`（PC-only）
  对含 LUT 的 Program 是必须的。同一串行切片内连续的 SiLU 卷积只在首层
  卷积任务里装表，后续层复用 core0 已加载的 `kSiluLut`；一旦追加任何并行
  任务就清除该状态，因此不会跨并行组/切片复用。
- direct-offset SiLU：任务体前部写 `kSiluDirectLut`（同 LUT loader 的 1026
  项写入）；dense direct 用 `DATA_FORMAT=0x48000005`（FP16 out/FP32 proc）、
  `BS_OW_CFG=0x126`、surfaces=2，depthwise direct 用
  `DATA_FORMAT=0x48000002`（FP16 proc）、`BS_OW_CFG=0x36e`、surfaces=4；
  后者若用 FP32 proc + `0x36e` 会漏写最后一个 atom 的后 16 通道。消费者
  `input_offset` 通过 `CNA PAD_CON1`（0x1184）写入 FP16 偏移，放在 CNA
  配置末尾；LO 表/`BN_ALU` 的平移量必须与 host API 的 bias 平移一致。
- 权重以流式方式读取：weight bank 需求按
  `min(3, ceil(weight_bytes/32768))` 预留，其余 bank 留给特征 band；
  band 规划与 CBUF 划分在同一算子的所有 task 间保持一致。
- depthwise 通道 tiling：`Tile` 的 `c0` 以 32 为步进，tile 的输入偏移为
  `(c0/8)*H*W*16`，权重偏移为 `c0*tap*2`，bias 偏移为 `c0*4`，输出
  （silu 为 FP32 中间缓冲）偏移为 `(c0/4)*Hout*Wout*16`（非 silu 为
  `(c0/8)*Hout*Wout*16`）。grains 采用对所有已知抓包不小于厂商值的保守
  上限（dense 用 `ceil(1024/entries)+2`，depthwise 的 `entries` 按
  `min(C,32)` 计算）；需要 `grains <= 1023`。

## 2. MatMul 寄存器编码依据

RK3588 与 RK3566 的 CNA/CORE/DPU 字段位置和布局不同，因此 RK3588 编码器
是独立实现，不调用 `src/arch/rk356x/` 的寄存器编码。指令体编码为 108 个
qword；任务使用 `enable_mask=0x0d`、`op_idx=0`、`int_mask=0x300`，
PC tail 由公共 `Program::submit()` 生成。

实现依据包括 RK3588 NPU 的公开寄存器说明、厂商 `rknpu` 驱动 ABI，以及公开
开源实现中的寄存器配置资料。编码器的输出已用离线生成的参考寄存器体做过
逐 word 对照，覆盖 normal/native A 与 M split 样例；这只是寄存器级一致性
检查，不替代板端验证。

关键硬件约束：

- FP16 Feature 通道原子为 C2=8；MatMul 权重原子为 N0=16、K0=32。
- normal A 的 CNA 行 stride 和 weight bank 预留与 native A 不同；native A
  需要按 8-channel Feature 布局读取，且按 M 切块时使用 full-M 的地址 stride。
- native-D 输出通过 DPU `SURF_STRIDE = full_M * 16` 和
  `SURFACE_ADD = full_M * 32` 写入无 plane padding 的 `[N/8][M][8]`。
- PC `PC_REGISTER_AMOUNTS` 使用两 word 单位；公共 `PcChainSpec` 已提供
  `amount_scale=2`。

## 3. 运行环境（已解除阻塞）

当前工作机为 Orange Pi 5 Plus（RK3588），内核
`6.12.0-current-rockchip-rk3588`。此前文档记录的“无 `/dev/dri`、无 rknpu
设备”已不再成立：现已有 `/dev/dri/card1`（DRIVER=RKNPU，卡 1，render
节点 `/dev/dri/renderD129`），内核日志 `rknpu 0.9.8 20240828`，设备树
`rockchip,rk3588-rknpu`，SoC=rk3588、3 核、IOMMU=yes，当前用户属于
`render`/`video` 组可直接访问。

`test_device_smoke` 与 `test_rk3588_matmul` 已在实机通过（见第 4 节）。

## 4. 实机验证记录

环境：`/dev/dri/card1`（RKNPU），rknpu 0.9.8（版本字段 `0x38c`），
SoC=rk3588，3 核，IOMMU=yes。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

结果（2026-12-29）：

- `device_smoke`：通过（打开 card1，识别 3 核）。
- `rk3588_host_layout_regs`：通过（host 布局与寄存器体离线对照）。
- `rk3588_fp16_matmul`：通过，normal/native A 各形状均 0 mismatch：
  `40x64x64`、`1050x64x32`（2 个 task）、`3000x64x32`
  （3 个 M tile；默认 3 核并行、`set_core_limit(2)` 2 核、
  `set_core_limit(1)` 串行，结果与 CPU 参考一致）。
- `rk3588_fp16_ew`：通过，Add/Sub/Mul/Max 在 `16x8x8`、`64x20x20`、
  `64x80x80` 上均 0 mismatch（Mul 最大误差约 2e-3，为 FP16 舍入）；
  ReLU 在 `8x8x16`、`20x20x32` 上 0 mismatch；Div 在三种形状上通过
  （最大误差约 0.0104，FP16 舍入）；广播 Add/Mul/Div 在 `16x8x8` /
  `64x20x20` 上通过。另新增 `32x160x160` Add（819200 元素）和
  `64x100x80` 广播 Mul（512000 元素），覆盖大尺寸逐元素通道并行路径；
  `64x80x80`（409600 元素、C64）覆盖 C>=32 的较低门槛；新增
  `16x160x160`（409600 元素、C16）与 `32x80x80`（204800 元素、C32）
  覆盖本轮 C16/C32 定向门槛。Sigmoid 新增
  `64x80x80`、`128x40x40`，SiLU 新增 `64x80x80_silu`，覆盖独立激活的
  并行通道带路径；`64x80x80_silu_2core` 和 `64x80x80_silu_1core` 覆盖融合
  SiLU 在 2 核并行与 1 核串行回退下的结果。
- `rk3588_concat_split`：通过，concat（`16+32+16`@20×20、`64+64`@40×40）
  与 split（`16+16+32`@20×20、`8+24`@80×80）逐元素一致。
- `rk3588_conv`：通过 21 个用例、0 mismatch（或 FP16 舍入级误差），覆盖
  dense（8×8×16→16 k3、8×8×32→16 k1、12×12×16→32 k3s2p1、128×128×16 分
  band、16×20×32×32 融合 SiLU、48×48×64→32 分 band+SiLU）、depthwise
  （16×16×32 有无 SiLU、20×20×80→80 有无 SiLU、40×40×80→80、80×80×80→80
  多 band+32/32/16 通道 tiling）、compact C3（16×16×3→16、s2 W=16、128×128
  banded）、C=80 普通卷积（20×20 与 80×80）、C=128→256 k3s2、N=8 有无
  SiLU。最大误差 ≤0.004。另新增 `n4`（C=16→4 k1）、`c512n64`（512→64
  k3s1p1 20×20 SiLU）、`c256n256`（256→256 k3s1p1 20×20 SiLU），以及
  host-weight 单块/分块用例 `raw_dense_silu`、`raw_dw_silu`、`raw_tiled_silu`
  （C=256,N=16,H=32,W=72,k3s2，单块可行，不再触发通道分块）和 `raw_tiled`，
  以及真正不可单块的 `raw_chan_tiled_silu`/`raw_chan_tiled`
  （C=768,N=16,H=4,W=36,k3s1p1，{128×6} 分块），均 0 mismatch。
  `c80h80`/`dw80h80`（512000 元素）、`c64n64h80`（409600
  元素）、`c16n16h160` 与 `c16n32h160`（409600 元素，N=16/32）以及
  `c16n16h80`（204800 元素）覆盖了并行 FP32→FP16 转换路径；
  `c64n64h40`（59M MAC、单 band）
  覆盖了均衡三 band 空间并行路径；`c16n32h80`（29.5M MAC、单 band、轻权重
  k3）覆盖了 25–50M 轻权重补充规则；`c32n32h80`（59M MAC、2 band、轻权重
  k3）与 `c128n256_40`（52.4M MAC、2 band、轻权重 1×1）覆盖了 2-band
  轻权重补充规则；`k1_qk`（20×20 32→400 1×1）与 `k1_c128n256_20`
  （20×20 128→256 1×1、SiLU）覆盖 1×1 权重主导三 tile 路径；
  `c128n64_40`（13.1M MAC）与 `c128n80_40`（16.4M MAC）
  覆盖 10M 以上两带轻权重细分路径；`c80h80`（4→6 band）、`c96n64h80`（5→6 band）与
  `c32n32h160`（7→9 band）覆盖多 band 平衡规划；`c512n256_k1`（2 band，
  转换需 1 个
  对齐填充）与 `c64n64h100w80`（4 band，需 2 个填充）覆盖非整数倍任务的
  转换融合；`c256n256`（单 band、3 个输出通道
  tile）与新增的 `dw96_tile_band1`（100×20×96 depthwise、3 个通道 tile）
  覆盖了转换任务并入卷积并行组的路径；`c128n256_s2` 及其
  `c128n256_s2_2core` 变体（2 个空间 band × 3 个通道 tile，3 核与 2 核）
  覆盖了行 band/组合区域转换融合。新增 `lut_reuse`（同一串行切片内两个
  连续 SiLU 卷积）验证 LUT 复用后输出与拆成两个 Program 完全一致（max diff
  0）；`rk3588_conv_parallel` 另验证
  64×64×64→64 k3s1p1 SiLU 卷积在
  1 核与 3 核下逐元素差为 0，以及 MaxPool(PPU)→多 band 卷积的串行/并行
  边界无差异。`tests/test_architecture` 同时验证两端的通道分块计划与尺寸查询。
  本轮新增 direct-offset SiLU 用例：`raw_direct_offset_silu`（偏置扫描
  `[-80,30]`）、`raw_direct_offset_conv`、`raw_direct_offset_c256`、
  `raw_direct_offset_dw`、`raw_direct_c64n64h80`、`raw_direct_c128n128h40`、
  `raw_direct_s2`、`raw_direct_c80`、`raw_direct_c256k1`、`raw_direct_dw64`、
  `raw_direct_dw256`、`raw_dw256_nosilu`、`raw_dw64_nosilu`，以及
  `raw_direct_offset_chain`、`raw_direct_offset_chain3`、
  `raw_direct_offset_chain_mixed`、`raw_direct_offset_cv3`、
  `raw_direct_offset_cv32pair`、`raw_direct_offset_dwchain`、
  `raw_direct_offset_dwdirect` 等两层至四层补偿链；覆盖 padding、
  input_offset、depthwise、256→256 通道 tile，全部 0 mismatch（最大误差约
  0.003）。另新增 `raw_direct_offset_wide`（宽表 0..300 偏置扫描）、
  `raw_direct_offset_mid`（Q9 表 0..150 偏置扫描），两者都含 -1000/-80
  的 LE underflow 检查，以及 compact C=3 direct 的
  `c3_direct_s2`、`c3_direct_banded`、`c3_direct_mid`（Q9）。新增
  `batch_silu`（320×320×16→32 k3s2，15 band/3 lane 的分组转换路径）以及
  `raw_direct_offset_add_chain`（direct+normal 经 Add 后接
  padded SiLU conv）与 `raw_direct_offset_pool_concat`（direct 经 MaxPool
  与 Concat 后接 conv），最大误差分别约 0.001 与 0.00035。新增
  `conv2d_add` RK3588 用例：serial/parallel 的 SiLU 与 no-SiLU 卷积、C=8
  低通道卷积、输出通道 tile 不均分（48/48/32）的 tiled SiLU，以及新增的
  宽输出空间 band 用例（`wide banded silu` 32→64、100×64 两个 band，
  `wide banded no-silu`，`wide banded tiled silu` 32→128、160×40 两个 band
  × 三个通道 tile），全部 0 mismatch、max diff 0；`rk3588_conv_parallel`
  新增 parallel batch 用例（两条独立 conv lane 合并、切片数量不一致的 lane
  合并、API 状态校验），输出 max diff 0。全量 `ctest` 37/37，约 77.7 s
  （`rk3588_conv` 51.22 s）；yolo ctest 5/5，约 0.56 s。
- `rk3588_pool_upsample`：通过，MaxPool（8×8×32 k5s1p2、20×20×64 k5s1p2、
  12×12×32 k3s1p1）与 Upsample（4×4×32、6×8×16、20×20×64）均 0 mismatch；
  `20x20x64` 覆盖 Upsample 通道组并行路径。
- `rk3588_softmax`：通过，C=16/H=4、8、12、20，C=32/H=20/scale=0.5，
  C=400/H=400/scale=0.176777、scale=2 以及 C=400/H=400 的 2 核回退用例，
  均 0 mismatch；C=400 三核用例覆盖整 head 单并行组路径（行 max 的 20×20
  两级二维 MaxPool、scale Mul、Exp2 loader/activation、行求和 20×20 两级二维
  depthwise 归约、row gather 与 Div），最大误差
  约 1.4e-5（scale=2 约 9.8e-5）；2 核回退约 1.1e-4；其余约 1e-3。
- `rk3588_layout_transforms`：通过，F2N/N2F 在 C=32/64/400、T=400 上
  0 mismatch（单任务 `[0,1,3,2]` DPU 转置）；c8t1、c8t1024 覆盖单任务尺寸
  边界，c8t1025/c8t2048/c8t4096 覆盖 T>1024 的 per-token 回退，c4096t400
  覆盖 H=C/8=512，c64t1 覆盖 N2F 小 T；B 打包 `N=400,K=32`、`N=64,K=400`
  （含声明目标已清零的变体）与 `N=400,K=416` 的完整 N 组批量路径与 host
  打包逐 word 一致；transpose `C=16,T=64`、`C=64,T=400`、
  `C=256,T=64`、`C=256,T=8` 与 `C=400,T=400` 均 0 mismatch；后两者覆盖
  `[0,2,3,1]` 通道转置路径（多组并行与单组任务）。`C=400,T=400` 覆盖内部 normal 行步长补齐到
  32 后的单任务 padded F2N 与完整块 B 打包，`C=16,T=64` 覆盖 `C` 补齐到 32 的边界，`C=64,T=400`
  覆盖 `t=t=400` 大 B 打包的零填充跳过与数据拷贝并行路径；`N=400,K=32`
  覆盖 K=32 连续拷贝捷径，`N=64,K=400` 覆盖已清零小包的数据并行路径。
- MatMul 新增 `400×32×400` 与 `400×400×64`（native A，非 32 倍数 N/K）
  0 mismatch。
- `rk3588_int8_conv`：通过，raw INT8→INT32 dense 3×3 stride 1/2 pad 1；覆盖 C/N 为 8/16/48/64/80/256/320/384/512/576、低通道尾部、多 band、320×320 s2 以及会触发权重 bank 张力的 320/384→576@40×40 s2，raw INT32 与 CPU int64 参考 0 mismatch。编码器为每个 task 保证 ≥4 行输入，并为 int8 权重流额外预留一个 CBUF bank；非 RK3588 或缺少设备时跳过。
- 其余 RK356x 硬件测试按 SoC 条件跳过（不把跳过计为通过）。

注意：实机测试需当前用户可访问 NPU 的 DRM 节点（属于 `render` 组）。

## 5. 后续工作

1. ~~实机确认单核 MatMul 与 PC chain（含 2 个以上 task）~~ 已完成。
2. ~~将三核拆分和 `subcore_task[]` 路由接入提交层~~ 已完成（并行组 +
   同步屏障；MatMul M tile 为第一个并行组，1/2/3 核实机通过）。
3. 继续优化 RK3588 attention：当前 yolo.cpp 的 C2PSA attention 已在 NPU
   上完成（QK^T、Softmax、PV、layout、B 打包），qB 打包与 v 的 K 尾拷贝已
   消除。实测 yolo26s 每个 attention 块中 probs 转置约 0.9 ms（已由跨 head
   合并 identity MatMul 降低 4–6%），softmax 融合组约 0.5 ms，PV 1×1
   conv 约 0.16 ms。attention 的 PE depthwise 已改为按 head 拆分并去掉
   vflat concat，算子约 2.1–2.3×，12 轮模型级配对为中性到约 8% 提升。
   HCT 内启用 EW 缩放、跨 head 列拼接转置、head 合并和 V 转置合并均已实测
   不可行或不占优；后续候选包括把 softmax 除法融合进 B 打包/转置（需新的
   EW 兼容性验证）、减少 HCT 任务数，或继续优化 PV 输入与 V 的打包路径。
   仍可补齐广播 Sub、normal-A 非 32 倍数 K、Softmax 非 4 倍数 H。通道分块、
   权重打包和尺寸查询已经收进库的 host-weight `Program::conv2d` 与 `Device`
   接口，yolo.cpp 中不再保留 SoC 分支。
4. 为 RK3588 增加更多端到端模型测试；未验证的路径继续保持 `Unsupported`，
   不静默回退 CPU。当前 `test_rk3588_conv` 已覆盖 depthwise 通道 tiling 与
   邻接缓冲越界回归，新增卷积/算子时应保留同类用例。
5. 将多核调度从“并行组 + 屏障”扩展为显式多链计划（TaskChain），支持
   跨算子同时运行与更细的负载均衡。

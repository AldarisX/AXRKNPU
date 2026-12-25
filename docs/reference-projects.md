# 参考项目分析

记录日期：2026-12-17。各仓库当前本地版本如下。

## 1. `open_rknpu2_lm_infer`

路径：`/home/aldaris/source/open_rknpu2_lm_infer/`  
版本：`7f33fd9`（2026-12-17）  
License：AGPL-3.0-only  
平台：Linux RK3588，原厂 `rknpu` 内核驱动 >= 0.9.6。

### 结论

这是 RK3588 的 Rust LLM 推理引擎。它本身主要是 LLM 模型实现、KV cache、调度和服务层，直接对 RKNPU 自研算子库的封装在它的 `native/rk_npu_matmul` 子模块里，即 `rknpu2_matmul_open`。

- 证明了一件事：**不依赖 `librknnrt.so`、不生成 `.rknn`，可以完全在用户态通过 RKNPU DRM 设备做推理**；
- 但只支持 RK3588（README 明确说 Linux RK3588、原厂 rknpu 驱动 >= 0.9.6）；
- 它的模型/量化格式是 LLM 的压缩张量，不包含通用 YOLO 算子；
- 如果最终目标是 RK3566/RK3568，不能直接移植它的 NPU 代码；
- AGPL-3.0-only，若 `yolo.cpp` 是闭源项目，直接复制代码有很强的许可证影响。

对当前项目的主要价值：**验证“无需厂商运行时”这条路可行，并且展示了完整的设备/内存/任务提交/性能调优工程结构。**

## 2. `rknpu2_matmul_open`

路径：`/home/aldaris/source/rknpu2_matmul_open/`  
版本：`9a03d49`（2026-12-17）  
License：AGPL-3.0-only（第三方声明中有待澄清的上游来源）  
平台：RK3588，Linux `rknpu` DRM 驱动 >= 0.9.6。

### 能力

公开接口包含：

- FP16/BF16/TF32 GEMM/BMM（原始 `rk_npu_mm`）
- typed W8A8 GEMM（INT8→INT32，输入/输出可为 FP16/FP32）
- W4A8/W4A4/INT4 等 LLM 量化矩阵乘
- Fused W4A8 gate/up + SwiGLU/FFN
- MoE kernel
- FP16 Attention（GQA/MHA/MQA）与 MLA
- Add + RMSNorm（固定形状）
- autotuning cache、mmap 权重、split-K、多核调度

**没有的接口：**

- 通用 Conv2D
- Depthwise Conv
- MaxPool/AveragePool/PPU pooling
- Upsample/Resize
- Concat/Split/Transpose 通用 kernel
- 通用 SiLU/Sigmoid/Softmax（只有 LLM Attention 特定融合）

README 的 GDN 部分甚至明确写着 **CPU Conv/SiLU**；因此它不是 YOLO 算子库。

### 可借鉴的底层设施

- 打开 `rknpu` DRM render 节点，查询驱动版本/IOMMU；
- `rknpu` ioctl ABI：内存创建/映射/销毁/sync、submit、GEM/PRIME；
- NPU 可见内存分配（GEM/dmabuf、cacheable/non-cacheable、IOMMU domain）；
- 寄存器命令 word 编码：`(target << 48) | (value << 16) | reg_offset`；
- PC-chain 任务提交、多核划分、超时与计时；
- 数据路径的 FPGA/硬件寄存器枚举报头（`cmac`, `CNA`, `CORE`, `DPU`, `DPU_RDMA` 等）；
- FP16 GEMM 的权重重排、split-K、设备侧 task 链（`rk_npu_mm_run_device`、`export_f16_batch_tasks` 等）。

### 对 YOLO 的局限

即使把 1×1 Conv 映射为 FP16 GEMM，3×3 Conv 也只能通过 im2col + GEMM 实现；depthwise、pool、upsample、concat 等仍缺。对于“无 `.rknn` 的自研 YOLO”，它只能贡献设备层和矩阵乘部分，不解决最核心的卷积 kernel。

### 许可证

AGPL-3.0-only。**如果直接源码复用，整个衍生作品需要按 AGPL 处理；如只参考公开硬件文档和寄存器说明独立实现，需要做合规评估。** 不要把这部分作为闭源产品的“随便借代码”。

## 3. `rk3568-npu`

路径：`/home/aldaris/source/rk3568-npu/`  
版本：`cd7c0b0`（2026-08-26）  
License：内核模块 GPL-2.0（fork 自 mainline `accel/rocket`）；Mesa patch 遵循 Mesa MIT；仓库其他部分 MIT。  
平台：RK3568（README 说明基于 ODROID-M1）；主线 `accel/rocket` + Mesa/Teflon。

### 已跑通的能力

根据其 README（2026-08-25 状态）：

- MobileNetV1/V2、ResNet18 全网络在 NPU 上运行；
- **YOLOv8n INT8 320×320 端到端**：backbone、neck（nearest upsample 用 DPU）、三个检测头在 NPU，只有 DFL 尾部留在 CPU；
- 支持 Conv、depthwise、Add、MaxPool/AveragePool（PPU）、Concat、FullyConnected、SiLU（DPU LUT 融合）、2x Upsample（DPU_RDMA unpooling）、C2f 的 Channel Slice/Quantize/PAD 通过寻址重定向；
- 整个图通过 PC-chain 合成一个 job 提交；
- 在 bus.jpg 上检测结果与 CPU 相同，14.9 ms vs 70 ms CPU（NPU 8 ms，320×320 配置）；
- 提供单算子 probe、整网对比、厂商命令抓取和寄存器比较工具。

### 关键限制

- **只支持 UINT8/INT8 量化**。代码里没有 FP16 卷积/DPU 路径；
- 依赖 **TFLite 量化模型** 和 Mesa Teflon TFLite delegate，不是直接读 `.pt`；
- 需要主线 `accel/rocket`（带自定义 UAPI 扩展）和 Mesa 的定制分支；
- 目前验证的是 YOLOv8n（不是 YOLO11/YOLO26）；Attention/MatMul/Softmax 不在该栈的支持范围，reshape/softmax 留在 CPU；
- 有尺寸/形状约束（例如 >2047 像素不委托、pool kernel ≤ 8、concat 对齐条件）；
- 与 `rknpu2_matmul_open` 的 RK3588 寄存器约定不同，不能直接混用；
- 结果主要是在 320×320 上验证的，640×640/FP16/其他 SoC 需要另行测量。

### 对当前项目的价值

这是目前**与 YOLO 最接近的开源实现**，可以作为自研 RK3568 NPU 算子库的模板：

- 已验证的 Conv / depthwise / pooling / concat / SiLU / upsample 寄存器生成方式；
- 数据布局（8-channel feature atomics、8×32 KiB CBUF、RK3568 权重布局、int8 处理）；
- DPU LUT SiLU、PPU pooling、PC-chain 单 job；
- 单算子 probe 与反向分析方法；
- MIT 许可比 AGPL 更友好。

问题是它不是独立 C++ 算子库，而是挂在 Mesa/Teflon 里的；要接入 `yolo.cpp`，需要把寄存器/布局逻辑移植成独立后端，不能直接链接。

### 其配套工具

- `capture/capture.c`：LD_PRELOAD 拦截 runtime ioctl，抓 BO/submit；
- `tools/rknn_regcmd.py`：从 `.rknn` 提取/解码 regcmd，按 PC tail 切任务；
- `tools/rknn_diff.py`：比较厂商 dump 和 `RKT_DUMP`；
- `tests/`：单算子模型套件、整网比较、`yolo_cmp.py`、`replay.c`。

这些工具和 probe 模型对后续自研非常有帮助，但注意其 `models/` 是 TFLite 模型，不是 RKNN 模型。

## 4. `rknpu_test`

路径：`/home/aldaris/source/rknpu_test/`  
性质：本机的厂商 RKNPU 实验/测试目录（非 git 仓库）。

现有内容：

- `README.md`：记录 RK3566 / Orange Pi 3B 上的调用方式、实测结果和数据类型支持；
- `rknn/lib/librknnrt.so.v2.2.0`、`librknnrt.so.master`（2.5.0）；
- `rknn/include/rknn_api.h`、`rknn_matmul_api.h`；
- `src/`：`infer_test`、`matmul_test`、`bench_model` 等；
- `rknn/models/`：本地已有 MobileNetV1 RKNN 模型，以及 `yolo/yolov5s-640-640_rk3566_rk3568.rknn`（原有文件，非本次下载）；
- `docs/`：RKNN2 开发指南和算子支持文档（PDF）；
- 构建结果 `build/`。

### 记录中的硬件事实（来自其 README）

- 板子 Orange Pi 3B，RK3566，kernel 6.1.115 vendor，RKNPU 驱动 0.9.8；
- `/dev/dri/card1`，render node `/dev/dri/renderD129`；
- 整网推理调用链：`rknn_init` → `rknn_inputs_set` → `rknn_run` → `rknn_outputs_get`；
- MatMul API：RK3566 支持 `INT8×INT8→INT32` 和 `FP16×FP16→FP32`；
- 整网 FP16 模型可由 `do_quantization=False` 生成，内部按 FP16 计算；
- 注意 B_layout 坑：`B_layout=0` 会运行但输出全 0，需 `B_layout=1` + `rknn_B_normal_layout_to_native_layout()`。

该目录适合查厂商 API 行为和硬件能力，但本身是厂商 runtime 依赖路径，不是无转换方案。

## 5. `yolo.cpp` 当前架构

路径：`/home/aldaris/source/yolo.cpp/`  
版本：`8605d13`（2026-12-17）  
注意：仓库根目录没有 LICENSE 文件。

相关事实：

- 入口 `src/main.cpp` 从 `.pt` 读取，调用 `build_model_from_pt` 构建 IR；
- `--backend` 只支持 `cpu`（以及编译进来的 `onednn`、`hip`、`vulkan`）；
- `Backend` 接口在 `src/graph.h`：`prepare(Model&)`、`set_input`、`run`、`get`、可选逐节点 timing；
- 模型输出是三个检测头；`src/post.cpp` 按 NCHW、每头 `nbox+nc` 通道、DFL/NMS 解码；
- 现有模型变体：YOLOv8 / YOLO11 / YOLO26 detect；
- 当前 `.pt` 读取器/IR 保存 FP32 host 权重；FP16 是后端内部存储/计算选项；
- `--compare` 用 CPU 参考对比所有输出，阈值 `max|diff| < 1e-2`；
- 当前二进制/CMake 以 Windows/MSVC 和 CLI 为主，但代码有一些跨平台分支；实机现在是 Linux/aarch64。

这对自研 NPU 后端的影响：

- **适合**：后端可在 `prepare()` 里生成规划/命令；输出头可保持 NCHW FP32 供现有 post 复用；
- **需要修改**：新增后端注册、设备后端构建选项、Linux/aarch64 构建、NPU 内存/任务、逐节点调试/回读会受限（融合后不一定能任意节点 `get`）；
- 若采用 FP16 自研路线：权重在加载时 FP32→FP16，激活 FP16，最后 `get` 转回 FP32 交给 post；
- 若采用 INT8 路线：必须给 IR/权重增加 per-tensor/per-channel scale/zero point、校准和反量化，改动远大于 FP16。

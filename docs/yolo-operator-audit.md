# yolo.cpp 算子需求审计（只读分析，不修改 yolo.cpp）

本文件记录对 `/home/aldaris/source/yolo.cpp` 及其六个模型（yolov8n/s、yolo11n/s、yolo26n/s）的只读分析。
按用户要求，本会话不修改 `yolo.cpp`，最终由用户在 `yolo.cpp` 项目中引用 AXRKNPU 库。

## 1. 实际图中出现的算子

使用 `yolo.cpp` 自带的 `YOLO_NODES=1` 图转储和源码 `src/build_model.cpp` 核对：

- **Conv**：dense 或 depthwise（groups == C），可选 bias，SiLU 通过 `ConvAttrs.act` 融合进 Conv epilogue。
- **Add**
- **Concat**：仅 channel 轴（axis=1）
- **Split**：C2f/C3k2 为 channel 轴；attention 为 axis=2
- **Upsample**：nearest 2x
- **MaxPool**：SPPF，k=5、s=1、p=2
- **Reshape**
- **Transpose**：attention 中每 head 最后两维转置（perm `{0,1,3,2}`）
- **MatMul**：batched `[B, heads, M, K] @ [B, heads, K, N]` 语义，但 NCHW 存储时 `n=1, c=heads`
- **Softmax**：attention 的最后一个轴（axis=3）
- **Mul**：attention 的标量缩放（`scale = 1/sqrt(key_dim)`）

`Op::Silu` 没有出现在这三个模型的图中（所有 SiLU 都融合进 Conv）；当前图构造器也没有发出 `Sigmoid`、`Sub`、`Div`、`Identity` 节点。它们只在各后端枚举中保留。

## 2. 各模型层结构

- YOLOv8n/s：Conv、C2f、SPPF、Concat、Upsample、Detect，无 attention。
- YOLO11n/s：包含 C2PSA attention（每模型 1 个）。
- YOLO26n/s：包含 C2PSA，且 decode/backbone 中还有 attention（每模型 2 个）。

## 3. Attention 精确形状（yolo11n/26n 与 yolo11s/26s）

- heads(`nh`)：n 模型 = 2，s 模型 = 4
- key_dim(`kd`) = 32，head_dim(`hd`) = 64
- 序列长度 N = 20*20 = 400
- 通道块 C = nh*(2*kd + hd)：
  - nh=2 → 256（qkv 输入 128，输出 256）
  - nh=4 → 512（qkv 输入 256，输出 512）

每 head 的序列：

```
Reshape [1,C,20,20] -> [1,nh,128,N]
Split axis=2 -> q:[1,nh,32,N], k:[1,nh,32,N], v:[1,nh,64,N]
Transpose q last dims -> [1,nh,N,32]
MatMul qT @ k -> [1,nh,N,N]        # [400,32] @ [32,400]
Mul scalar 1/sqrt(32)
Softmax axis=3 -> [1,nh,N,N]
Transpose attn last dims -> [1,nh,N,N]
MatMul v @ attnT -> [1,nh,64,N]    # [64,400] @ [400,400]
Reshape -> [1,C,20,20]
Add with depthwise pe(v) [1,C,20,20]
proj 1x1 Conv
```

## 4. 卷积形状清单

唯一输入通道 C：

`3, 8, 16, 32, 48, 64, 80, 96, 128, 192, 256, 384, 512, 768, 1024`

唯一输出通道 N：

`4, 8, 16, 32, 64, 80, 128, 256, 512`

卷积核 / stride / groups：

- `1x1 s1 g1`
- `3x3 s1 g1`
- `3x3 s2 g1`
- `3x3 s1 g=C`，C ∈ `{64, 80, 128, 256, 512}`（depthwise）

明确的低通道例外：

- `C=3`：首层 `640x640 -> 320x320`，N=16/32，k3 s2 p1，带 bias/SiLU；AXRKNPU 的 compact C=3 路径已支持（bias/SiLU 已验证，640x640 首层需在集成时最终确认）。
- `C=8`：YOLO11/26 的 C3k2 出现 `[1,8,H,W] -> [1,16,H,W]` 的 3x3 dense 卷积；**现已支持**（权重补到C16，输入用 NPU channel copy 补零通道，支持 bias/SiLU，`test_conv_lowc`）。
- `N=4`：YOLO26 Detect 的 1x1 输出回归层（`cv2.x.2`，C=16/32 → N=4）；**现已支持**（权重/输出补到N8，NPU 拷贝前4通道，bias 自动补齐；`test_conv_lowc`）。

其他 C/N 都是 16/8 的倍数；depthwise 的 C=80 仍满足 C%16（80=5×16）和 N%8。

## 5. AXRKNPU 当前覆盖情况

| yolo.cpp 所需 | AXRKNPU 现状 | 结论 |
|---|---|---|
| Conv dense k1/k3、s1/s2、bias、融合 SiLU | C%16或C8、N%8或N4、k≤7、Wout≥1、空间 tiling/流式已实现 | 支持所有常规层；C8/N4 已补齐 |
| Conv depthwise（g=C，C=64/80/128/256/512） | depthwise 路径支持 C%16、N=C、k≤7、bias/SiLU | 形状满足；集成时需按 groups==C 走 depthwise |
| 首层 C=3 compact | `conv2d_compact_c3` 支持 compact 输入/权重、bias、融合 SiLU、banding | 已支持；640x640 首层需最终验证 |
| Add | 同形状 FP16 Feature Add，C%16 | 图中 Add 通道均为16倍数，支持 |
| Concat axis1 | channel copy，要求每段 C%16 | 图中 axis1 chunk 为16倍数，支持 |
| Split axis1 | channel split，要求每段 C%16 | 图中 axis1 chunk 为16倍数，支持 |
| Split axis2（attention） | 通过 channel split + `reshape_feature` 视图实现；已在 C2PSA attention 模块测试中验证 | 已支持该数据流 |
| Upsample 2x | `upsample2x` 已实现；已验证到 C256/20×20→40×40、C128/40×40→80×80、C64/80×80→160×160 | 已支持并验证 |
| MaxPool k5 s1 p2 | PPU MaxPool 支持 C%4、矩形核≤8；已验证 C128/20×20、C256/40×40 以及 SPPF 三次链式 MaxPool | 已支持并验证 |
| Reshape（4D） | 已实现零拷贝 `Device::reshape_feature`（C 与 H*W 不变）、Feature↔normal 转换、逻辑转置；C2PSA attention 中 split/reshape/合并已验证 | 已支持该数据流 |
| Transpose（每 head 最后两维） | Feature↔normal、逻辑 Feature 转置（`transpose_feature`，含 C=400×400）均已实现 | 已支持并在 C2PSA attention 中验证 |
| MatMul（batched/heads） | 公开 `matmul_normal_a`/`matmul_native_a` 支持 automatic M tiling（含 400x400x64）、K=400、C-feature FP16 输出；无 FP32 输出、按 head 调用 | 已有 C2PSA 多头 attention 集成验证 |
| Softmax（attention C=400/H=400） | 纯 NPU `[C,H,1]` Softmax 已验证 C=400,H=400，最大误差约8.6e-5 | 已在 C2PSA 多头 attention 模块中验证 |
| 标量 Mul（attention scale） | `Program::scale` 已实现（每通道广播 Mul），C%16，已验证 | 已支持 |
| Sigmoid / SiLU / ReLU / Sub / Div | Sigmoid、独立 SiLU/ReLU（纯 NPU 组合）、同形状 Sub/Div 已实现；当前图未发出 | 非当前模型必需；Conv 融合 SiLU 已覆盖 |

## 6. 建议的集成顺序

1. `C=8` 输入 dense conv 与 `N=4` 输出 conv 已补齐（内部补到16通道/8输出 + NPU channel copy），非 attention 层和 YOLO26 Detect 回归头已具备算子条件。
2. 在 `yolo.cpp` 的 Backend 适配层中：
   - 将 `[1,C,H,W]` 映射为 AXRKNPU Feature `[C,H,W]`；
   - BN 折叠在 host/权重打包阶段完成；`ConvAttrs.act=SiLU` 映射到 `Conv2dAttrs.silu`；
   - groups==C 映射到 depthwise；C=3 首层映射到 compact C3 API；
   - 其余 Add/Concat/Split/Upsample/MaxPool 可直接映射到现有 Program API。
3. QK+Softmax 已通过内部 FP16 MatMul + `feature_to_normal` + B 打包 + `Program::softmax` 验证；剩余 attention 需要 PV 的第二方向转置（当前 Softmax 只能得到 P Feature/P^T normal，无法得到 P normal 或转置 Feature）以及 per-head 拆分/reshape。
4. 标量 Mul 可先折叠进 attention 的评分缩放，或增加标量逐元素 API。
5. 完整 attention 打通后，再按与 CPU 输出逐层对比验证 YOLOv8/11/26。

## 7. 结论

当前库已经覆盖 YOLOv8 主体算子、首层 C=3 compact（含 bias/SiLU）以及 Softmax 本体；距离直接挂接 YOLO11/26 仍主要有三类工作：
- head 级别的 Reshape/Split/Transpose 布局转换；
- batched/head attention 的 MatMul→Softmax→PV 数据流。

最终回归（2026-12-18）：`ctest` 23/23 通过，含 SPPF 完整块（C256→cv1 C128→3×MaxPool→concat C512→cv2 C256）、C2PSA 多头 attention/PSABlock/外层 wrapper、大形状 MaxPool/Upsample 与大尺寸 MatMul 自动分块；库不链接厂商运行时，不修改 yolo.cpp。

# RKNN-Toolkit2 / librknnc 静态逆向

日期：2026-12-17  
对象：`rknn_toolkit2-2.5.0-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl`（官方 arm64 wheel，非 RKNN 模型）  
解包位置：`/tmp/rknn_toolkit2_extract/`  
当前状态：**只做了静态结构和符号分析，尚未恢复寄存器级具体编码，也没有实现代码。**

## 0. 关于 PyTorch 和模型

- PyTorch 不是逆向所需的东西。之前安装 PyTorch 是为了让 RKNN-Toolkit2 能 `import` 并运行，因为它的 Python 导入链依赖 `torch`。
- **静态逆向 `librknnc.so` 完全不需要 PyTorch，也不需要 `.rknn` 模型。**
- 用户明确要求不要下载 RKNN 模型。后续不要以“先下载/生成一个 `.rknn`”为前提开始工作。
- 本地的 wheel 是之前为了读取编译器而获取的工具包（不是模型）。如果 `/tmp` 被清理，不要自动重新下载；先向用户确认。

## 1. wheel 包结构

解包后，Python 层主要是 Cython 编译出的 `.so` 包装：

- `rknn/api/rknn.py`：`RKNN` 顶层 API
- `rknn/api/rknn_base*.so`：`RKNNBase.build`、`_build_rknn`、`export_rknn`、`accuracy_analysis` 等
- `rknn/api/rknn_compiler*.so`：Cython 包装，暴露 `RKNNCompiler.build`、`RKNNCompiler.build_dynshape`、`RKNNConvShape`、`RKNNNormalize`、`RKNNConfig` 等符号
- `rknn/api/rknn_runtime*.so`：runtime/inference 包装
- `rknn/api/graph_optimizer*.so`、`ir_graph*.so`、`quantizer*.so`、`quant_utils*.so`、`codegen*.so`、`rules/conv*.so` 等
- `rknn/base/convertor/`：ONNX/TensorFlow/TFLite/torch 等前端转换器
- `rknn/base/from_compiler/rknn/fbs/Model*.so` 等：FlatBuffers 模型 schema 的 Python 模块
- `rknn/3rdparty/codegen/`：**运行时代码示例/辅助库，不是编译器源码**（包含 `main.cc`、`rknn_app.cc` 等，用 `librknnc` 做推理，不要误当成 compiler 实现）
- 真正的核心编译器：**`rknn/api/lib/linux-aarch64/librknnc.so`**

文件/版本：

| 项 | 值 |
|---|---|
| toolkit 版本 | 2.5.0（`rknn/VERSION` 为 `2.5.0`） |
| librknnc 大小 | 约 29.4 MB |
| librknnc 格式 | ELF64 AArch64 共享库 |
| librknnc SHA256 | `fdff36d69a8c8a85f81602054f40c9b3b4a4dc90d3bdf8f245ad77d3350f5eac` |
| wheel 路径 | `/tmp/rknn_toolkit2-2.5.0-cp311-aarch64.whl` |
| wheel SHA256 | `15d4dd7146fa51bac7cb2921dd5798201b177ffc4b8d1912656ad83fd99a6ffa` |
| 解包目录 | `/tmp/rknn_toolkit2_extract/` |

## 2. 编译器入口和调用链

`librknnc.so` 的动态符号中能找到：

- `RKNNCompiler_build`
- `RKNNCompiler_build_dynshape`
- `RKNNCompiler_simulator`
- `RKNNCompiler_simulator_dynshape`
- `rknn::RKNNCompiler::build()`
- `rknn::RKNNCompiler::run(onnc::Module&)`
- `rknn::RKNNCompiler::run()`
- `rknn::RKNNCompiler::build_dyn_shape(unsigned int)`
- `ifNeedInsertTransposeForBatchConv`
- `checkConvWeightSparseType`

`rknn_compiler*.so` 的 Cython 符号中能看到 `RKNNCompiler.build`、`RKNNCompiler.build_dynshape`、`RKNNConvShape`、`RKNNNormalize.serializeToString` 等，说明 Python 层的 `build` 最终会走 `RKNNCompiler_build`。

它不是“几个算子函数的集合”，而是：

```
Python/Cython 配置、加载、量化、图优化
        ↓
librknnc.so
        ↓
ONNC 图/PassManager
        ↓
RKNNBackend 代码生成
        ↓
regcmd + task + .rknn 容器
```

## 3. 已确认的 ONNC / RKNN pass 名称

从 `.rodata` 中的 RTTI 名称提取，可确认存在以下类（**不代表已确认实际执行顺序**）：

### 图构建/优化

- `RKNNModelBuildPass`
- `RKNNFlatcModelBuildPass`
- `RKNNModelExportPass`
- `RKNNModelRegCmdbuildPass`
- `RKNNFuseOptimizerPass`
- `RKNNBypassNodePass`
- `RKNNConcatBypassPre`
- `RKNNDuplicateWeightPass`
- `RKNNReplaceConstantTensorPass`
- `RKNNFreeSharedTensorsPass`

### Tiling / 布局 / 权重准备

- `RKNNTilingPass`
- `RKNNTileChannel`
- `RKNNTileGroupConv`
- `RKNNTileFcBatchFuse`
- `RKNNTurnAutoPad`
- `RKNNConvStrideFixPass`
- `RKNNWeightTransposePass`
- `RKNNCPUWeightTransposePass`
- `RKNNLayoutMatchPass`
- `RKNNMultiSurfacePass`
- `RKNNAddFirstConv`
- `RKNNAddConvBias`
- `RKNNAddConvWeightSparse`
- `RKNNAllocateConvCachePass`
- `RKNNPerChannelPrep`
- `RKNNBnQuant`

### 内存/量化/代码生成

- `RKNNSubGraphMemoryPlanPass`
- `RKNNMemStatisticsPass`
- `RKNNProfileAnalysisPass`
- `RKNNBandwidthProfilePass`
- `LinearScanMemAlloc`
- `BuildMemOperand`
- `BuildSlotIndexes`
- `LiveIntervals`
- `LiveValueMatrix`
- `TensorSel`
- `CodeEmit`
- `BuildQuantizations`
- `InterpreterPass`
- `RKNNOperatorIdGenPass`
- `RKNNExtractCustomOpAttrs`
- `RKNNSetOpTargetPass`

完整的 240 个 RTTI 类名已经保存到 [../data/rknnc-rtti-classes.txt](../data/rknnc-rtti-classes.txt)。

### 卷积相关类/后端名

- `onnc::ConvLower`
- `rknn::ConvPipeline`
- `rknn::ConvActivation`
- `rknn::RKNNBackend`
- `ConvForTP_NC1HWC2_2_NCHW`
- `ConvForTP_NC1HWC2_2_NCHW_V2`
- `ConvForTP_NC1HWC2_2_NW1HCW2`
- `ConvForTP_NC1HWC2_2_NW1HCW2_V2`
- `ConvForTP_NC1HWC2_2_NCHW_Lite`
- `ConvForTP_NC1HWC2_2_NW1HCW2_Lite`
- `ConvLayoutConnFactory`
- `ConvTransposeLower`
- `exConvStreamingLower`

这说明卷积 lowering 不是简单的一个 switch，而是卷积策略、布局转换、tiling、寄存器生成分层的。

## 4. `.rknn` 输出结构线索

- 包内有 `rknn/base/from_compiler/rknn/fbs/Model`、`Shape`、`ShapeRange` 等 FlatBuffers 生成模块。
- 字符串中有 `npu_network_bin_graph`、`RKNN_OP_NNBG`、`regcmd`、`subgraph%d regcmdbuffer size`、`total regcmd buffer size` 等。
- 说明编译器导出的是带 FlatBuffers 图/元数据的容器，同时把 NPU regcmd/task 缓冲区嵌入其中。
- 结合 runtime 捕获结果（见 [runtime-reverse.md](runtime-reverse.md)），最终 `.rknn` 中确实包含完整的 NPU 指令流。

## 5. 调试/诊断线索

`librknnc.so` 中的 `RKNN_*` 字符串包括（完整列表见 [../data/rknnc-debug-env.txt](../data/rknnc-debug-env.txt)；该文件是原始字符串筛选，包含一些 MatMul 类型常量，不全是环境变量）：

- `RKNN_DUMP_DIR`
- `RKNN_DUMP_QUANT`
- `RKNN_DUMP_TXT_TENSOR`
- `RKNN_TILE_ANALYSIS`
- `RKNN_FORCE_TILE_NUM`
- `RKNN_TILE_CHANNEL_SPLIT_VIEW`
- `RKNN_BANDWIDTH_PROFILE`
- `RKNN_CONV_WEIGHT_SPARSE`
- `RKNN_INTERNAL_MEM_TYPE`
- `RKNN_WEIGHT_MEM_TYPE`
- `RKNN_SRAM_TENSOR_SIZE`
- `RKNN_MIN_TIMEOUT_MS`
- `RKNN_INNER_LOOP_ENABLE`
- `RKNN_EXP_CLIP_ENABLE`
- `RKNN_OP_NNBG`
- `RKNN_LOG_LEVEL`

Python 层还出现 `DEBUG_RKNNC_VERBOSE`、`DEBUG_DISABLE_RKNNC`、`DEBUG_SAVE_ALL_SHAPE_RKNN`、`DUMP_Q`、`DUMP_Q` 等字符串。  
这些字符串为以后做**动态观察**提供了入口，但当前用户阶段不做依赖模型/运行工具链的实验；它们对静态定位也有帮助，因为可以反查使用这些环境变量的代码。

卷积/regcmd 相关诊断字符串已提取到 [../data/rknnc-conv-strings.txt](../data/rknnc-conv-strings.txt)，例如：

- `Conv banks num invalid, input_bank_num: %d, weight_bank_num: %d`
- `Conv failed to tile argb mode layer!`
- `Conv: Invalid stride height of %d. Must be an integer in [1, 7]`
- `Conv: Invalid pad_* of %d. Must be an integer in [0, 15]`
- `Conv min_weight_banks > 3, OutputName : %s`
- `Failed to find a legal channel tile partition: channels=%d, CNA limit=%d`
- `init Job Regcmd and Task Tensors failed`
- `regcmd buffer size: %zu, task buffer size: %zu`
- `subgraph%d regcmdbuffer size: %zu, taskbuffer size: %zu`
- `total regcmd buffer size: %zu, task buffer size: %zu`

这些是定位 `RKNNModelRegCmdbuildPass`、卷积 tiling 和寄存器生成逻辑的良好字符串锚点。

## 6. 符号情况

- `.symtab`/调试信息不存在。
- `.dynsym` 中有约 1091 个非 UND 函数；包括公开 API、ONNC/protobuf/ONNX 的导出函数和大量模板弱符号，但大多数 RKNN 内部方法没有名字。
- `.data.rel.ro` 中有 RTTI 类型信息和 vtable；可利用类型名找到 pass/后端类的 vtable，再反推出对应函数地址。
- `.eh_frame` 存在（具备函数范围信息），可用于在剥符号情况下划分函数边界。

## 7. 建议的静态逆向方法（下一步）

目标不是恢复整个 Toolkit，而只恢复 **FP16 YOLO 所需算子的命令生成**。

优先顺序：

1. **定位 `RKNNModelRegCmdbuildPass`**
   - 找到该 RTTI 类型名和对应 vtable；
   - 从 vtable 的 `run`/虚函数槽进入实现；
   - 通过 `init Job Regcmd...`、`regcmd buffer size` 等字符串交叉引用定位 regcmd 生成函数。
2. **定位卷积后端**
   - 从 `onnc::ConvLower`、`rknn::ConvPipeline`、`RKNNBackend` 的 RTTI/vtable 入手；
   - 结合 `ConvForTP_*`、`RKNNTilingPass`、`RKNNTileChannel` 看布局/tile 如何决定寄存器值。
3. **确定 FP16 分支**
   - 根据 `dtype` 枚举和 FP16 相关字符串/常量区分 INT8/FP16 路径；
   - 重点提取 1×1、3×3、stride 1/2、pad、depthwise 的 CNA 配置。
4. **写出独立命令生成器**
   - 不复刻量化、自动混合精度、完整 ONNX 算子集；
   - 只接受 `yolo.cpp` 的 IR 子集；
   - 输出 FP16 权重/激活和 CNA/DPU/PPU 命令。
5. **验证**
   - 没有厂商 `.rknn` 时，用 `yolo.cpp` 的 CPU 参考和逐层输出在板端对比；
   - 需要建立自己的数值测试与容差，不能依赖原厂 runtime 的 dump。

### 不建议的方向

- 尝试完整反编译 29 MB 的 `librknnc.so`；
- 试图恢复 Toolkit 的完整量化/自动混合/所有算子支持；
- 仅靠静态逆向而没有任何可运行验证（最终必须上板验证）。

## 8. 已知限制

- 尚未恢复任何具体的寄存器值/命令序列；以上还只是结构级信息。
- 字符串和 RTTI 只能证明类/路径存在，不能证明 pass 执行顺序。
- 当前没有 FP16 `.rknn` 样本，也没有 YOLO 的 FP16 `.rknn`（且用户要求不要下载模型）；后续要么完全静态恢复，要么另找用户允许的验证方式。
- 用户要求不要下载任何 RKNN 模型，因此后续不要用“下载现成 YOLO `.rknn`”作为默认步骤。
- 许可/合规风险：`librknnc.so` 是厂商闭源工具链的一部分；逆向、复制代码或再分发需评估许可和合同风险。

# librknnrt.so 逆向与实机捕获

日期：2026-12-17  
对象：`/home/aldaris/source/rknpu_test/rknn/lib/librknnrt.so.v2.2.0`（软链 `librknnrt.so` 指向它）  
平台：RK3566 / Orange Pi 3B，Armbian，内核 `6.1.115-vendor-rk35xx`，RKNPU 驱动 `0.9.8`，Linux aarch64。

## 1. 二进制概况

| 项目 | 值 |
|---|---|
| 文件 | `librknnrt.so.v2.2.0` |
| 大小 | 7,192,616 bytes |
| 格式 | ELF64 AArch64 共享库，小端 |
| 版本 | `librknnrt version: 2.2.0 (c195366594@2024-09-14T12:18:56)` |
| SHA256 | `1170e5f99f2db7ed4d3a4c2bdbed941b7363bd090e0c28b4e210f40614327911` |
| 符号 | 没有 `.symtab`；动态符号中约 640 个 FUNC；导出 RKNN SDK API 函数约 35 个 |
| 另一个本地版本 | `librknnrt.so.master`，`2.5.0 (74ea630ce8@2026-09-30T09:41:17)`，SHA256 `4b6cc575bedf8952b13db4b1190fa3b3d2ac213f00be774ff6ccd19d651970c0` |

动态符号包含公开 API（`rknn_init`、`rknn_run`、`rknn_query`、`rknn_inputs_set`、`rknn_outputs_get`、`rknn_outputs_release`、`rknn_matmul_*` 等）和大量 C++/模板弱符号，但内部实现函数已被剥离。

与卷积有关的字符串包括：

- `Meet unsupported conv`
- `Conv: Not support dtype of tensor: Dynamic weight!`
- `Conv min_weight_banks > 3, OutputName : %s`
- `min_weight_banks > 3 && m_Target == RKNNTarget::RKNPU_F2, do conv with ChannelTile`
- `min_weight_banks > 7 && m_Target == RKNNTarget::RKNPU_W1, do conv with ChannelTile`
- `min_weight_banks > 8 && m_Target == RKNNTarget::RKNPU_W2, do conv with ChannelTile`
- `Conv...` 相关布局/回退信息

这些字符串说明 runtime 内确实有部分卷积相关逻辑，但**单凭字符串不能说明它是编译器**。下面的实测用于判断它到底在固定模型路径上做了什么。

## 2. 实机捕获方法

使用 `rk3568-npu` 仓库的 `capture/capture.c`，把输出目录从 `/rknpu_replay` 改为 `/tmp/rknpu_replay`，编译为 LD_PRELOAD 库：

```bash
sed 's#/rknpu_replay#/tmp/rknpu_replay#g' \
  /home/aldaris/source/rk3568-npu/capture/capture.c > /tmp/capture_rknn.c
gcc -shared -fPIC -O2 -o /tmp/capture.so /tmp/capture_rknn.c -ldl

cd /home/aldaris/source/rknpu_test
LD_PRELOAD=/tmp/capture.so \
  ./build/infer_test \
  rknn/models/mobilenet_v1_rk3566_rk3568.rknn \
  rknn/models/dog_224x224.jpg \
  rknn/models/synset.txt
```

说明：该测试模型是本地 `rknpu_test` 目录原本就有的 MobileNetV1 RKNN 模型，**不是本次下载的模型**。用户后续要求不要下载 RKNN 模型；这个实验只用于理解 runtime 的行为，不代表后续方案必须依赖它。

捕获工具在第一次 `RKNNNPU` 提交时记录所有 BO（`MEM_CREATE`）和 submit 结构，并 dump BO 内容及 post-run 内容。

## 3. 捕获结果

一次 submit：

- `flags=0x5`
- `timeout=6000`
- `task_start=0`
- `task_number=53`
- `core_mask=1`
- `iommu_domain_id=0`
- `task_counter=53`

BO：

| BO | DMA 地址 | 大小 | 用途（推测） |
|---|---:|---:|---|
| 0 | `0xfffff000` | 4096 | task descriptor 数组 |
| 1 | `0xffbc7000` | 4,423,680 | 权重 + 尾部 regcmd |
| 2 | `0xffa1a000` | 1,757,184 | 中间数据/其他 |
| 3 | `0xff9f5000` | 151,552 | 数据/权重 |
| 4 | `0xff9f4000` | 4096 | 数据/输出 |

任务描述符是 40 字节（8 个 u32 + 1 个 u64，packed）。第 0 个任务：

```
flags=0, op_idx=1, enable_mask=0x1f, int_mask=0x300,
int_clear=0x1ffff, int_status=0, regcfg_amount=0x85,
regcfg_offset=0, regcmd_addr=0xffff0d40
```

`regcmd_addr=0xffff0d40` 落在 BO1 内部（`0xffbc7000 + 0x429d40`），说明命令流并不一定单独占一个 BO。

## 4. 从 `.rknn` 提取命令流并对比

使用 `rk3568-npu/tools/rknn_regcmd.py` 的函数：

```python
import importlib.util
spec = importlib.util.spec_from_file_location(
    'r', '/home/aldaris/source/rk3568-npu/tools/rknn_regcmd.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

data = open('/home/aldaris/source/rknpu_test/rknn/models/'
            'mobilenet_v1_rk3566_rk3568.rknn', 'rb').read()
off = m.find_regcmd(data)          # 这里为 0（表示字对齐方式）
words = m.words_from(data, off)
tasks, span = m.split_tasks(words, verbose=False)
# 53 个任务，6729 个有效 word；命令流起始文件偏移 0xb3c0
```

然后从 BO1 按每个任务的 `regcmd_addr` 和 `regcfg_amount` 读取 `amount+4` 个 qword（body + 4 个 PC tail），与 `.rknn` 中提取的任务比较。

结果：

- 任务总数 53；
- 可一一对齐比较 52 个任务（第 52 个任务因模型提取/尾部对齐长度差 1 个 word，未纳入严格比较）；
- 这 52 个任务共有 **258 个 qword 不同**；
- 差异全部集中在地址类寄存器：

| target/block | 寄存器 | 含义 |
|---|---|---|
| `0x0201` CNA | `0x1070` | `FEATURE_DATA_ADDR` |
| `0x0201` CNA | `0x1110` | `DCOMP_ADDR0` |
| `0x1001` DPU | `0x4020` | `DST_BASE_ADDR` |
| `0x2001` DPU_RDMA | `0x5018` | `SRC_BASE` |
| `0x2001` DPU_RDMA | `0x5020` | `BS_BASE` |
| `0x0101` PC | `0x0010` | `PC_BASE_ADDRESS` |

**没有被 runtime 改写的部分**包括卷积的 shape、stride、padding、权重布局、tile、量化参数、LUT 数据等。也就是说，动态的只有分配到的 DMA 地址。

## 5. 结论

对于这个静态固定模型：

1. `.rknn` 文件内已经包含完整的 53 个 NPU 任务和 regcmd 流；
2. `librknnrt.so` 把命令流复制到 NPU 可见内存；
3. runtime 根据实际 BO 地址填充 CNA/DPU/DPU_RDMA/PC 的基地址字段；
4. 填充 task 数组并提交一次；
5. 输入输出转换、FP32 输出、后处理由 runtime/CPU 处理。

因此：

- **`librknnrt.so` 不是通用 `.pt` → NPU 命令的编译器**；
- 真正生成卷积命令、tiling、布局和量化参数的是 `.rknn` 编译阶段（RKNN-Toolkit2）；
- 逆向 `librknnrt.so` 对实现自研 runtime 的“内存/任务提交/地址重定位”部分很有用，但不能直接得到通用卷积 kernel 生成器。

## 6. 限制与后续验证

- 该证据只覆盖**一个本地 INT8 模型**，输入是 INT8 NHWC、输出为 FP16；不能直接推断所有 FP16/YOLO/动态形状/多核模式的行为。
- 对 52 个任务做严格比较；第 52 个任务有解析长度差异，未纳入严格比较。不影响“变化仅在地址寄存器”的整体结论，但严格逐任务统计应以改进后的脚本重跑。
- 2.5.0 runtime（`master`）存在同样类别的卷积字符串，但未做同样的实机对比。
- 对“动态形状、多核、自定义算子、CPU fallback”等路径，runtime 仍可能有真正计算/改写命令的行为，需要单独验证。

## 7. 相关临时文件（可能被系统清理）

- `/tmp/rknpu_replay/`：BO dump、`submit.bin`、`meta.txt`（大文件，非必要）
- `/tmp/capture.so`、`/tmp/capture_rknn.c`
- `/tmp/infer_capture.out`、`/tmp/infer_capture.err`
- `/tmp/rknnrt.dis`：`librknnrt.so` 的 objdump 结果

详细原始 `meta.txt` 关键内容：

```
flags=0x5 timeout=6000 task_start=0 task_number=53 core_mask=1 iommu_domain_id=0
task_obj_addr=0xffff3bd3446c0400 task_base_addr=0x0
bo idx=0 handle=1 dma=0xfffff000 size=4096
bo idx=1 handle=2 dma=0xffbc7000 size=4423680
bo idx=2 handle=3 dma=0xffa1a000 size=1757184
bo idx=3 handle=4 dma=0xff9f5000 size=151552
bo idx=4 handle=5 dma=0xff9f4000 size=4096
task_array_bo=0
priority=0 task_counter=53
```

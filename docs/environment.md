# 环境、文件与复现方式

记录日期：2026-12-17。

## 当前机器

```
hostname: orangepi3b
arch: aarch64
distro: Armbian 26.8.3 (Debian 12 bookworm)
kernel: 6.1.115-vendor-rk35xx
python: 3.11.2
```

RKNPU：

- 驱动：`rknpu` 0.9.8（本地 `rknpu_test/README.md` 与实测记录）
- `/dev/dri/card1`，`/dev/dri/renderD129`（当前 renderD129 存在）
- 读取 `/sys/kernel/debug/rknpu/version` 需要 root/调试权限，本次普通用户读不到
- 可用设备节点：`/dev/dri/card0`、`card1`、`card2`、`renderD128`、`renderD129`、`renderD130`
- 当前用户 `aldaris` 在 `render` 组中

## 可用工具

已确认存在：

- `readelf`、`objdump`、`nm`、`strings`、`aarch64-linux-gnu-objdump`、`c++filt`
- `gcc`、`g++`
- `python3` (3.11.2)
- `curl`、`wget`、`unzip`、`tar`
- `/tmp/pip.whl`（pip zipapp，用于临时安装依赖）

没有的：

- `ghidra`、`radare2`、`gdb`（本次未发现）、`capstone`、`pyelftools`、`lief`、`angr`
- 系统默认没有 `pip` / `ensurepip`

如果要继续做更深的反汇编，可以用 `/tmp/pip.whl` 安装 `capstone`、`pyelftools` 到临时目录，但这次不需要 PyTorch。

## 用户约束（务必遵守）

1. 不要下载 RKNN 模型。
2. 不要假设有现成 `.rknn` 模型可用，也不要把“先下载 YOLO `.rknn`”作为起点。
3. 静态逆向不需要 PyTorch；不要为了逆向再安装/依赖 PyTorch。
4. 如果 `/tmp` 中的文件丢失，先阅读本记录并向用户确认；不要擅自重新下载厂商工具链或模型。
5. 当前原始任务要求只读分析，`yolo.cpp` 尚未修改。

**2026-12-17 后续补充**：用户进一步明确本项目不接入 `yolo.cpp`，而是独立开发通用算子库。用户也已明确允许在本机使用已有的 RKNN-Toolkit2 合成小型 FP16 对照模型（不下载模型，产物只放在 `/tmp`，不进入算子库、仓库或发布）。本文件后面“只读分析”的表述是当时的状态记录；现在已在 `include/`、`src/`、`tests/` 开始实现算子库。

## 本地参考仓库

| 路径 | commit | 说明 |
|---|---|---|
| `/home/aldaris/source/yolo.cpp` | `8605d13` | 当前项目；无 LICENSE |
| `/home/aldaris/source/open_rknpu2_lm_infer` | `7f33fd9` | RK3588 Rust LLM 引擎，AGPL |
| `/home/aldaris/source/rknpu2_matmul_open` | `9a03d49` | RK3588 直接寄存器 GEMM 库，AGPL |
| `/home/aldaris/source/rk3568-npu` | `cd7c0b0` | RK3568 开源 Rocket/Teflon YOLOv8n INT8 栈，MIT/GPL |
| `/home/aldaris/source/rknpu_test` | 非 git | 本机厂商 RKNPU 实验目录 |

## 已有 RKNN 相关文件（本地原本就有，非本次下载）

- `/home/aldaris/source/rknpu_test/rknn/lib/librknnrt.so`
  - 软链到 `librknnrt.so.v2.2.0`
- `/home/aldaris/source/rknpu_test/rknn/lib/librknnrt.so.v2.2.0`
- `/home/aldaris/source/rknpu_test/rknn/lib/librknnrt.so.master`（2.5.0）
- `/home/aldaris/source/rknpu_test/rknn/models/mobilenet_v1_rk3566_rk3568.rknn`
- `/home/aldaris/source/rknpu_test/rknn/models/yolo/yolov5s-640-640_rk3566_rk3568.rknn`
- `/home/aldaris/source/rknpu_test/rknn/include/rknn_api.h`、`rknn_matmul_api.h`

**本次分析没有下载任何 RKNN 模型。** 上述模型是本地已有文件。`librknnrt` 捕获实验使用了其中的 MobileNetV1 模型；后续不要把使用/下载模型作为默认步骤。

## 本次临时产物（`/tmp`，可能被清理）

- `/tmp/rknpu_replay/`：实机抓取的 5 个 BO、submit 结构、`meta.txt`（约 13 MB）
- `/tmp/capture.so`、`/tmp/capture_rknn.c`：LD_PRELOAD 捕获库
- `/tmp/infer_capture.out`、`/tmp/infer_capture.err`：测试输出与捕获日志
- `/tmp/rknnrt.dis`：`librknnrt.so` 的完整 objdump 文本（较大）
- `/tmp/rknn_toolkit2_extract/`：解包后的 RKNN-Toolkit2 2.5.0（不是模型）
  - 核心：`rknn/api/lib/linux-aarch64/librknnc.so`
  - Python 接口：`rknn/api/rknn.py`、`rknn/api/rknn_compiler.cpython-311-aarch64-linux-gnu.so` 等
- `/tmp/rknn_toolkit2-2.5.0-cp311-aarch64.whl`：之前下载的 toolkit wheel（非模型）
- `/tmp/rknn_env/`：临时 Python 依赖（含 torch，仅为试运行 toolkit；静态逆向不需要，可忽略/删除）
- `/tmp/pip.whl`：pip zipapp

若 `/tmp` 被清理，工具链/库不在磁盘上，需要用户重新提供或授权获取；不要自行下载。

## 复现 `librknnrt.so` 捕获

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

捕获库会在第一次 RKNPU submit 时：
- 记录所有 MEM_CREATE BO 的 handle/dma/obj/size；
- 把第 0 个 submit 结构写入 `submit.bin`；
- 映射并 dump 所有 BO 的前后内容到 `boNN.bin` / `boNN.post.bin`。

备注：`capture.c` 对每次 submit 只抓第一次；如果要观察多 job、多模型需要改 `done` 逻辑。

## 复现“`.rknn` 命令流 vs 运行时内存”对比

```bash
cd /home/aldaris/source/rk3568-npu
python3 - <<'PY'
import importlib.util, struct
spec = importlib.util.spec_from_file_location('r', 'tools/rknn_regcmd.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

data = open('/home/aldaris/source/rknpu_test/rknn/models/'
            'mobilenet_v1_rk3566_rk3568.rknn', 'rb').read()
off = m.find_regcmd(data)          # 字对齐方式，不是命令流起点
words = m.words_from(data, off)
tasks, span = m.split_tasks(words, verbose=False)
# tasks: 53; span: 6729 words

# 从 /tmp/rknpu_replay/bo01.bin 的 0xffbc7000 DMA 基址读取 regcmd；
# 任务描述符位于 bo00.bin，40 字节/任务。
PY
```

更完整的地址/比较细节见 [runtime-reverse.md](runtime-reverse.md)。

## 复现 `librknnc.so` 静态线索

```bash
L=/tmp/rknn_toolkit2_extract/rknn/api/lib/linux-aarch64/librknnc.so

# 版本
strings -n 8 "$L" | grep -m1 'librknnc version\|RKNN SDK\|2\.5\.0'

# 导出的 compiler API
readelf -Ws "$L" | awk '$4=="FUNC" && $7!="UND" {print $8}' \
  | c++filt | grep -E 'RKNNCompiler|Conv|RKNNBackend|CodeEmit'

# RTTI pass 类
strings -n 8 "$L" | grep -E '^N4onnc|^N4rknn' | sort -u

# 反汇编
aarch64-linux-gnu-objdump -d --no-show-raw-insn "$L" > /tmp/rknnc.dis
```

本次已从中提取：

- RTTI 类/Pass：`../data/rknnc-rtti-classes.txt`
- `RKNN_*` 字符串：`../data/rknnc-debug-env.txt`
- 卷积/regcmd 诊断字符串：`../data/rknnc-conv-strings.txt`

## 后续继续的建议入口

1. 先读 `/home/aldaris/source/AXRKNPU/README.md`。
2. 确认用户是否仍要求 FP16 + 无 `.rknn`；如果允许 INT8，则 `rk3568-npu` 已经提供可运行参考，无需从零逆向 Toolkit。
3. 如果继续静态逆向：优先定位 `librknnc.so` 中 `RKNNModelRegCmdbuildPass` 和 `rknn::ConvPipeline`，目标只是 FP16 YOLO 卷积/激活/池化子集。
4. 不要默认下载模型或安装 PyTorch；若确实需要工具链运行验证，先向用户确认许可和约束。

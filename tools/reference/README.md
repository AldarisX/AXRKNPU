# 本地合成参考模型工具

这些工具只用于逆向对照，**不参与算子库构建或运行**。算子库不依赖 RKNN-Toolkit2、`librknnrt.so` 或任何由工具链生成的文件。

用户已明确允许在本机使用已有的 RKNN-Toolkit2 生成小型合成模型，作为 FP16 卷积布局和寄存器的对照。这里没有下载模型；工具链和模型产物只放在 `/tmp`。

## 依赖

之前的会话把 RKNN-Toolkit2 2.5.0 解包在 `/tmp/rknn_toolkit2_extract`，并把 Python 依赖放在 `/tmp/rknn_env`。`make_conv.py` 需要：

- `rknn` Python 包（从上述解包目录加载）
- `onnx`、`numpy`
- 本机架构可运行的 RKNN-Toolkit2 库

## 生成

```bash
PYTHONPATH=/tmp/rknn_env:/tmp/rknn_toolkit2_extract \
  python3 tools/reference/make_conv.py ref_h5c16n8k3 5 5 16 8 3 1 0 1
```

参数依次为 `tag H W Cin Cout K stride pad groups`。脚本设置 `target_platform='rk3568'`、`float_dtype='float16'`、`do_quantization=False`，只生成一个无 bias、无激活的 Conv。

权重是一个可区分索引的合成模式，前 2048 个值在 FP16 中互不相同；更大的模型超过这个范围后会重复，只应使用前面的唯一区间分析布局。

## 运行和抓取

`rknn_runner.cpp` 用本地厂商 runtime 加载生成的 `.rknn`，填充确定的输入并运行。需要借用 `/tmp` 中的厂商头文件和库；它不会进入算子库链接。

抓取第一任务的 BO 可以使用 `rk3568-npu/capture/capture.c` 的 `LD_PRELOAD` 方式，把输出目录改到 `/tmp`。读取 BO 时注意模型可能把一个图拆成多次 submit，抓到的只是第一次 submit 的任务。实际分析结果见 `docs/register-atlas.md`。

不要把这些工具生成的 `.rknn`、`.onnx` 或抓取 BO 加入仓库或发布产物。

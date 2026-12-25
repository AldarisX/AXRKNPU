# RKNPU 监控工具 `rknpu_top`

更新日期：2026-12-25。实机：Orange Pi 3B（RK3566）、Armbian 26.8.3、Linux
6.1.115-vendor-rk35xx、`rknpu` 0.9.8。

`rknpu_top` 是一个类似 `top` 的 NPU 监控工具：实时刷新当前 NPU 利用率、频率、
电压、电源状态、IRQ 计数和温度，并列出当前持有 RKNPU DRM 节点的进程。它只读
内核接口，不链接 `librknnrt.so`，也不依赖本仓库的算子库，因此可以同时观察使用
厂商 runtime 的程序和使用 AXRKNPU 的程序。

工具源码：

- `tools/npu_monitor.hpp`
- `tools/npu_monitor.cpp`
- `tools/rknpu_top.cpp`

测试：`tests/test_npu_monitor.cpp`（host 测试，不依赖 root 和真实 NPU）。

## 快速开始

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j4 --target rknpu_top

# 真实 NPU 利用率在 debugfs 中，读取它需要 root
sudo ./build/tools/rknpu_top

# 无 root 也可以读取频率、温度、电源状态和 IRQ；load 显示 n/a
./build/tools/rknpu_top --once
./build/tools/rknpu_top --json
./build/tools/rknpu_top --all --limit 30 -d 0.5
```

实时界面只支持交互式终端（`TERM=dumb`、重定向或管道会拒绝进入实时界面；请改用
`--once` 或 `--json`）。实时模式按 `q` 或 Ctrl-C 退出，退出时会恢复终端状态。

选项：

| 选项 | 说明 |
|---|---|
| `-d, --delay SEC` | 刷新间隔，默认 1.0 秒，允许 0.1..3600 |
| `--once` | 采样一次并输出文本后退出 |
| `--json` | 采样一次并输出 JSON 后退出 |
| `--all` | 进程表包含所有当前用户可访问的进程，默认只列出 RKNPU 设备持有者 |
| `--no-procs` | 不扫描 `/proc/<pid>/fd`，跳过进程表 |
| `--limit N` | 进程表最多显示 N 行，默认 20；0 表示不限制 |
| `--no-color` | 禁用 ANSI 颜色（也支持 `NO_COLOR` 环境变量） |
| `-h, --help` | 显示帮助 |
| `-V, --version` | 显示版本 |

退出码：`0` 成功；`1` 参数错误、实时模式终端不满足要求或输出失败；`2` 没有发现
RKNPU DRM 设备。

## 界面

本机非 root 的实际输出：

```text
RKNPU top  |  rknpu 0.9.8  |  rockchip,rk3568-rknpu  |  2026-12-25 18:54:46  |  up 0d 01:25:36

NPU load (1s window): n/a
  需要 root 权限读取 /sys/kernel/debug/rknpu/load（Permission denied）；非 root 时无法获得 NPU 利用率
freq 900 MHz (range 200-900)   governor rknpu_ondemand   power suspended
IRQ n/a (total 5490)   Temp soc-thermal 42.5°C, gpu-thermal 39.4°C

Processes - RKNPU device owners
  NPU_FD = open RKNPU DRM fds; it is not NPU utilization
    PID USER       NPU_FD   %CPU      RSS STATE COMMAND
  (none)
```

有 root 且多核时的布局示例（以 RK3588 三核为例；多核解析和渲染由测试 fixture
覆盖，尚未在 RK3588 实机验证）：

```text
NPU    [########------------]  40%   load over last 1s
Core0  [####----------------]  20%
Core1  [########------------]  40%
Core2  [########------------]  40%
```

RK3566 单核只显示 `NPU` 总条。`NPU` 行的百分比是各核平均值的四舍五入；JSON 中
保留 `cores_percent` 和精确到 2 位小数的 `average_percent`。

进程表列：

- `PID`/`USER`/`STATE`/`COMMAND`：进程信息，`COMMAND` 来自
  `/proc/<pid>/cmdline`（空则用 `comm`）。
- `NPU_FD`：该进程当前打开的 RKNPU DRM 文件描述符数量。它**不是** NPU 利用率，
  只表示设备占用关系。
- `%CPU`：首次采样为进程自启动以来的平均 CPU 占用，后续为两次采样之间的差值。
- `RSS`：进程常驻内存。

用 `python3` 持有 `/dev/dri/card1` 和 `/dev/dri/renderD129` 时的实测结果：

```text
    PID USER       NPU_FD   %CPU      RSS STATE COMMAND
  18132 aldaris         2    0.0     7.0M S     python3 -c import os,time; fd=o~
```

## 数据源与语义

| 指标 | 内核接口 | 权限 | 语义和注意事项 |
|---|---|---|---|
| 利用率 | `/sys/kernel/debug/rknpu/load`，回退 `/proc/rknpu/load` | 通常需要 root | 每核最近 1 秒的忙碌百分比，分辨率 1%，驱动侧上限 100%；不是 MAC 算力利用率 |
| 频率 | `/sys/class/devfreq/<npu>/cur_freq`、`target_freq`、`min_freq`、`max_freq`、`available_frequencies`、`governor` | 普通用户 | 驱动未提供 devfreq 时回退到 debugfs `freq`（需要 root） |
| 电压 | `/sys/kernel/debug/rknpu/volt` | 需要 root | 单位微伏，工具换算为 V；读不到时省略，JSON 为 `available:false` |
| 电源状态 | `/sys/devices/platform/<npu>/power/runtime_status` | 普通用户 | `active`/`suspended` 等；不等于利用率，作业结束后电源域可能短暂保持 active |
| IRQ | `/proc/interrupts` | 普通用户 | 匹配包含 NPU 平台设备名（或 `npu`/`rknpu` 标记）的中断行并求和；首次采样没有速率 |
| 温度 | `/sys/class/thermal/thermal_zone*/{type,temp}` | 普通用户 | 显示全部 thermal zone；本机只有 `soc-thermal`、`gpu-thermal`，没有专门名为 NPU 的 zone |
| 驱动信息 | `/sys/module/rknpu/version`、`/sys/class/drm/*/device/uevent`、`dev` | 普通用户 | 当前得到 `rknpu 0.9.8`、`rockchip,rk3568-rknpu`、`card1`、`renderD129` |
| 进程占用 | `/proc/<pid>/fd/<n>` 的 `st_rdev` 与 RKNPU DRM 节点的 `dev` 比较 | 自己或 root | 只表示谁持有 RKNPU 设备；短暂 open/close 的进程可能采样不到 |

### 利用率的具体含义

本机 `rknpu` 驱动是 0.9.8；对应源码 [rknpu_debugger.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_debugger.c)、
[rknpu_drv.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_drv.c)、
[rknpu_drv.h](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/include/rknpu_drv.h)。

- `RKNPU_LOAD_INTERVAL` 为 1 秒；`rknpu_drv.c` 的 hrtimer 每秒把正在执行任务的
  占用时间累加到 `subcore_datas[i].timer.busy_time`，并把上一周期结果放到
  `total_busy_time`。正在执行的任务在每个 tick 也会被计入。
- `rknpu_load_show()` 用 `total_busy_time / (1e9/100)` 得到百分比并截断到 100。
  因此它是“最近一个 1 秒窗口内该核有任务在跑的时间占比”，不是每周期 MAC 实际
  运算占比，也不是算力或内存带宽利用率。一个被内存拖慢的卷积仍会把对应核记为
  接近 100%。
- 单核输出形如 `NPU load:  5%`；多核输出形如
  `NPU load: Core0: 20%, Core1: 40%, Core2: 40%,`。RK356x 是 1 个核，RK3588 是
  3 个核。
- 文件本身是 0444，但 `/sys/kernel/debug` 目录是 0700，所以普通用户无法穿越；
  本机实测非 root 读取返回 `Permission denied`。`CONFIG_ROCKCHIP_RKNPU_PROC_FS`
  在本机未启用，因此没有 `/proc/rknpu/load` 可用。
- 刷新间隔小于 1 秒不会提高利用率的时间分辨率；内核每 1 秒才更新一次数值。

### 为什么不用 devfreq 的 `load`

`/sys/class/devfreq/fde40000.npu/load` 在本机始终是 `100@900000000Hz`，空闲时
也不变，不能当作利用率：

- 驱动初始化时把 `devfreq->last_status.total_time` 和 `busy_time` 都设为 1；
- 本机当前 governor 是 `rknpu_ondemand`。对应 [rknpu_devfreq.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_devfreq.c)
  的 `devfreq_rknpu_ondemand_func()` 只返回 `ondemand_freq` 或 `previous_freq`，
  不调用 `devfreq_update_status()` 更新 busy/total 统计。

所以 `rknpu_top` 故意忽略 devfreq 的 `load`，不会在无 root 时悄悄拿它当利用率；
无 root 时明确显示 `n/a`。如果系统管理员把 governor 改成 `simple_ondemand`，
该文件的含义会不同，但工具仍不依赖它。

### 为什么没有每进程 NPU 利用率

驱动没有按进程、按 `drm_file` 统计 NPU 时间：

- `rknpu_job.c` 的提交/调度/完成路径只维护全局的 `subcore_datas[i].timer`；
  `rknpu_submit_ioctl()` 收到了 `drm_file`，但没有把任务耗时归属到它上面。
- 本机 `rknpu` 的 `/proc/<pid>/fdinfo/<fd>` 对 `card1`/`renderD129` 只显示通用的
  `pos`、`flags`、`mnt_id`、`ino`，没有 `drm-client`/`drm-engine` 统计。
- `debugfs` 的 `load` 是每核聚合值，无法反推出单个进程的份额。

因此本工具只列出“谁持有了 RKNPU DRM 节点”。这与现有 Rockchip 监控工具的做法
一致：例如 [rkdash](https://github.com/anand34577/rkdash) 也需要 root 读取
debugfs，进程表展示的是 accelerator ownership，而不是每进程 NPU 百分比。
[rknpu-exporter](https://github.com/yinguobing/rknpu-exporter) 也只暴露聚合的
load。

如果后续确实需要每进程归因，可考虑的方向（目前均未实现）：

1. **在 AXRKNPU 内部统计**：`Program::submit()` 当前是同步 ioctl（非 NONBLOCK，
   驱动会等待任务完成），可以在提交前后计时，并按 PID 写入
   `/run/rknpu-top/` 或共享内存供本工具汇总。只覆盖使用本库的程序，不覆盖厂商
   runtime。
2. **`LD_PRELOAD` 拦截厂商 runtime**：拦截 submit ioctl 或同步等待时间。侵入性
   较强，并且非阻塞提交、fence 等等待方式需要额外处理。
3. **内核侧按 `drm_file` 记账**：在 `rknpu_job.c` 中把 busy 时间累计到提交者，
   再通过 fdinfo 暴露。最准确，但需要维护内核补丁，超出本仓库范围。

## JSON 输出

`--json` 输出单个 JSON 对象，结构如下（只列结构和关键字段）：

```json
{
  "tool": "rknpu_top",
  "timestamp": "2026-12-25T10:54:46Z",
  "timestamp_unix": 1798196086,
  "uptime_seconds": 5136.090,
  "driver": {
    "found": true,
    "name": "rknpu",
    "version": "0.9.8",
    "compatible": "rockchip,rk3568-rknpu",
    "platform_device": "fde40000.npu",
    "drm_nodes": ["/dev/dri/card1", "/dev/dri/renderD129"]
  },
  "load": {
    "available": false,
    "window_ms": 1000,
    "resolution_percent": 1,
    "error": "需要 root 权限读取 /sys/kernel/debug/rknpu/load（Permission denied）；非 root 时无法获得 NPU 利用率",
    "cores_percent": [],
    "average_percent": null
  },
  "frequency": {
    "available": true,
    "source": "devfreq",
    "current_hz": 900000000,
    "target_hz": 900000000,
    "min_hz": 200000000,
    "max_hz": 900000000,
    "available_frequencies_hz": [200000000, 297000000, 400000000, 600000000, 700000000, 800000000, 900000000],
    "governor": "rknpu_ondemand"
  },
  "voltage": {"available": false, "volts": null},
  "power": {"runtime_status": "suspended"},
  "irq": {"matched": true, "count": 5490, "rate_per_second": null},
  "thermal_zones": [
    {"type": "soc-thermal", "celsius": 43.125},
    {"type": "gpu-thermal", "celsius": 39.444}
  ],
  "processes": {
    "scanned": true,
    "scope": "npu_clients",
    "limit": 20,
    "total": 0,
    "items": []
  }
}
```

字段说明：

- `load`：`available` 为 false 时 `cores_percent` 为空、`average_percent` 为
  `null`，`error` 给出原因；`window_ms`/`resolution_percent` 是 rknpu 0.9.8 的
  驱动常量。`average_percent` 是各核平均值的 2 位小数。
- `frequency`：`source` 为 `devfreq` 或 `debugfs`；缺失数值字段为 `null`。
- `voltage`：`volts` 是伏特，读不到时为 `null`。它只是工作电压，不是功耗。
- `power.runtime_status`：读不到时为 `null`。
- `irq`：`count` 是匹配中断行的累计计数；首次采样 `rate_per_second` 为 `null`，
  后续为相邻两次采样的计数差除以真实间隔。
- `processes.scope`：`npu_clients`（默认，只含持有 NPU DRM 节点的进程）、
  `all`（`--all`）、`disabled`（`--no-procs`）。`total` 是截断前的数量，
  `limit` 为 0 表示不限制。每个 item 包含 `pid`、`uid`、`user`、`name`、
  `cmdline`、`state`、`npu_fds`、`npu_nodes`、`cpu_percent`、`rss_bytes`；
  `cpu_percent` 未知时为 `null`。
- 所有字符串按 JSON 规则转义（引号、反斜杠、控制字符），命令行的 NUL 分隔符
  已转换为空格。

## 权限与降级

- 真利用率只能从 debugfs 读取。`sudo ./build/tools/rknpu_top` 是最简单的用法；
  管理员如果希望非 root 长期采集，应通过受控的 root 服务或系统级挂载策略只暴露
  需要的节点，不建议给通用可执行文件加 setuid 或放宽整个 debugfs 的权限。
- 非 root 时工具不会失败退出：`load` 显示 `n/a` 和中文 root 提示，其余可读指标
  照常显示；`--json` 中 `load.available=false`。
- 没有 root 时 `/proc/<pid>/fd` 只能读取当前用户能访问的进程，因此进程表可能不
  包含其他用户的 NPU 持有者；这一点也写入帮助文本。
- 本工具不调用 `reset`、`power`、`delayms` 等可写 debugfs 节点，不会改变 NPU 的
  复位、电源或频率策略。

## 构建与测试

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j4 --target rknpu_top test_npu_monitor
./build/tests/test_npu_monitor
ctest --test-dir build -R npu_monitor --output-on-failure
```

`test_npu_monitor` 用临时目录构造假 sysfs/debugfs/procfs，并用 `/dev/null` 的
字符设备号模拟 RKNPU DRM 节点，覆盖：

- 单核/三核 `load` 文本解析、空格与尾逗号、缺前缀、越界、重复/缺号 Core 等无效
  输入；
- debugfs 读取、procfs 回退、缺失源、格式错误、无权限提示；
- RKNPU DRM 节点发现（忽略 `rockchip-drm`）、devfreq/thermal/IRQ/voltage/uptime；
- `/proc/<pid>/fd` 中 NPU 描述符计数、节点去重、过滤与 `--all`；
- JSON 转义、文本渲染（n/a/root 提示/多核条/进程表）与 JSON 字段；
- `Sampler` 的完整采样路径与禁用进程表。

## 已知限制与后续

- 利用率窗口固定 1 秒、分辨率 1%，来自驱动 0.9.8；刷新更快只会重复读数。
- 目前只适配 `DRIVER=RKNPU` 的 DRM 节点和 `<platform>/devfreq` 目录布局；其他
  Rockchip NPU 驱动版本如果改变了 debugfs 输出格式或设备路径，需要适配。
- 多核输出格式由测试 fixture 覆盖，尚未在 RK3588 实机验证。
- 没有功耗（瓦特）和 NPU 内存占用统计；本机没有可用的功耗传感器接口，
  `CONFIG_ROCKCHIP_RKNPU_SRAM` 也未启用。
- 没有暂停、排序、进程过滤等交互键，只支持 `q`/Ctrl-C 退出；脚本请使用
  `--once`/`--json`。
- 进程表是采样时刻的快照，短生命周期进程可能错过；真正的每进程归因需要上面
  提到的库内记账或内核侧改动。

## 参考

- [rockchip-linux/kernel: drivers/rknpu](https://github.com/rockchip-linux/kernel/tree/develop-6.1/drivers/rknpu)
- [rknpu_debugger.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_debugger.c)
- [rknpu_devfreq.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_devfreq.c)
- [rknpu_drv.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_drv.c)
- [rknpu_drv.h](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/include/rknpu_drv.h)
- [rknpu_job.c](https://github.com/rockchip-linux/kernel/blob/develop-6.1/drivers/rknpu/rknpu_job.c)
- [rkdash（Rockchip 终端监控）](https://github.com/anand34577/rkdash)
- [rknpu-exporter](https://github.com/yinguobing/rknpu-exporter)

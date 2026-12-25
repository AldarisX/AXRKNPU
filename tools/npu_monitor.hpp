// npu_monitor.hpp - data collection and rendering for the rknpu_top tool
//
// This module deliberately does not link libnuma/rknpu or the RKNN runtime: it
// only reads kernel and procfs interfaces. Keeping it independent makes the
// monitor useful for processes that use the vendor runtime as well as for
// programs built against this repository.
#pragma once

#include <sys/types.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <map>
#include <string>
#include <vector>

namespace rknpu_top {

struct MonitorPaths {
    std::string sysfs_root = "/sys";
    std::string dev_root = "/dev";
    std::string debugfs_root = "/sys/kernel/debug";
    std::string proc_root = "/proc";
};

struct DrmNode {
    std::string name;   // card1 or renderD129
    std::string path;   // /dev/dri/card1
    dev_t rdev = 0;
    bool has_rdev = false;
};

struct DriverInfo {
    bool found = false;
    std::string name = "rknpu";
    std::string version;
    std::string compatible;
    std::string platform_dir;
    std::string platform_name;
    std::string devfreq_dir;
    std::string debugfs_dir;
    std::vector<DrmNode> drm_nodes;
};

struct LoadReading {
    bool available = false;
    // One entry per NPU core, in Core0..CoreN order, as percentages 0..100.
    std::vector<int> cores;
    std::string error;
};

struct FrequencyInfo {
    bool available = false;
    unsigned long long current_hz = 0;
    unsigned long long target_hz = 0;
    unsigned long long min_hz = 0;
    unsigned long long max_hz = 0;
    std::vector<unsigned long long> available_hz;
    std::string governor;
    std::string source;  // devfreq or debugfs
};

struct ThermalZone {
    std::string type;
    double celsius = 0.0;
};

struct ProcessRow {
    int pid = 0;
    unsigned int uid = 0;
    std::string comm;
    std::string command;
    std::string state;
    int npu_fds = 0;
    std::vector<std::string> npu_nodes;
    long long cpu_ticks = 0;
    double cpu_percent = -1.0;  // negative means unknown
    unsigned long long rss_bytes = 0;
};

struct IrqInfo {
    bool matched = false;
    unsigned long long count = 0;
    double rate_per_second = -1.0;  // negative means unknown (first sample)
};

struct Snapshot {
    std::time_t timestamp = 0;
    double uptime_seconds = 0.0;
    DriverInfo driver;
    LoadReading load;
    FrequencyInfo frequency;
    bool voltage_available = false;
    double voltage_volts = 0.0;
    std::string power_status;
    IrqInfo irq;
    std::vector<ThermalZone> thermal_zones;
    std::vector<ProcessRow> processes;
    bool processes_scanned = false;
    bool processes_include_all = false;
    int process_limit = 20;
    std::size_t process_total = 0;
};

struct SampleOptions {
    bool include_processes = true;
    bool include_all_processes = false;
    int process_limit = 20;  // 0 means unlimited
};

struct RenderOptions {
    int width = 80;
    bool color = false;
    bool live = false;
    double refresh_seconds = 1.0;
};

// Kernel load parsing is exposed separately so its two output shapes (RK356x
// single core and RK3588 three cores) can be tested without hardware.
LoadReading parse_load_text(const std::string& text);
DriverInfo discover_rknpu(const MonitorPaths& paths = {});
LoadReading read_npu_load(const MonitorPaths& paths = {});
FrequencyInfo read_frequency(const DriverInfo& driver,
                             const MonitorPaths& paths = {});
bool read_voltage(const MonitorPaths& paths, double* volts);
std::vector<ThermalZone> read_thermals(const MonitorPaths& paths = {});
IrqInfo read_irq(const MonitorPaths& paths, const std::string& platform_name);
double read_uptime_seconds(const std::string& proc_root);
std::vector<ProcessRow> scan_processes(const std::vector<DrmNode>& nodes,
                                       const std::string& proc_root,
                                       bool include_all);

std::string json_escape(const std::string& value);
std::string render_snapshot(const Snapshot& snapshot,
                            const RenderOptions& options);
std::string snapshot_to_json(const Snapshot& snapshot);

// Stateful sampler: keeps the previous CPU tick counts and IRQ count so live
// mode can report rates, and owns the one-time device discovery result.
class Sampler {
public:
    explicit Sampler(MonitorPaths paths = {});

    const DriverInfo& driver() const { return driver_; }
    const MonitorPaths& paths() const { return paths_; }
    Snapshot sample(const SampleOptions& options = {});

private:
    MonitorPaths paths_;
    DriverInfo driver_;
    std::map<int, long long> previous_cpu_ticks_;
    bool have_previous_sample_ = false;
    std::chrono::steady_clock::time_point previous_sample_time_{};
    unsigned long long previous_irq_count_ = 0;
    bool have_previous_irq_ = false;
};

}  // namespace rknpu_top

#include "npu_monitor.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace rknpu_top;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

class TempDir {
public:
    TempDir() {
        char pattern[] = "/tmp/rknpu_top_test_XXXXXX";
        const char* created = ::mkdtemp(pattern);
        if (created == nullptr) {
            throw std::runtime_error("mkdtemp failed");
        }
        path_ = created;
    }

    ~TempDir() {
        std::error_code error;
        fs::remove_all(path_, error);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

void put(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot write " + path.string());
    }
    stream.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!stream) {
        throw std::runtime_error("short write " + path.string());
    }
}

std::string stat_line(int pid, const std::string& comm, const std::string& state,
                      long long utime, long long stime, long long rss_pages) {
    std::ostringstream out;
    out << pid << " (" << comm << ") " << state
        << " 1 100 100 0 -1 4194304 0 0 0 0 " << utime << ' ' << stime
        << " 0 0 20 0 1 0 123 1000000 " << rss_pages
        << " 18446744073709551615 0 0 0 0 0 0 0 0 0 0 0 0 17 0 0 0 0 0 0 0 0 "
           "0 0 0 0 0 0\n";
    return out.str();
}

void add_process(const fs::path& proc_root, int pid, const std::string& comm,
                 unsigned int uid, long long utime, long long stime,
                 long long rss_pages,
                 const std::vector<fs::path>& fd_targets) {
    const fs::path directory = proc_root / std::to_string(pid);
    put(directory / "comm", comm + "\n");
    std::string cmdline = comm;
    cmdline.push_back('\0');
    cmdline += "--flag";
    cmdline.push_back('\0');
    put(directory / "cmdline", cmdline);
    put(directory / "stat", stat_line(pid, comm, "S", utime, stime, rss_pages));
    put(directory / "status",
        "Name:\t" + comm + "\nUid:\t" + std::to_string(uid) + "\t" +
            std::to_string(uid) + "\t" + std::to_string(uid) + "\t" +
            std::to_string(uid) + "\n");
    fs::create_directories(directory / "fd");
    int fd = 0;
    for (const fs::path& target : fd_targets) {
        fs::create_symlink(target, directory / "fd" / std::to_string(fd));
        ++fd;
    }
}

void add_drm_node(const fs::path& sysfs_root, const std::string& name,
                  const std::string& driver, const std::string& compatible,
                  unsigned int major_number, unsigned int minor_number) {
    const fs::path entry = sysfs_root / "class/drm" / name;
    put(entry / "device/uevent",
        "DRIVER=" + driver + "\nOF_COMPATIBLE_0=" + compatible + "\n");
    put(entry / "dev", std::to_string(major_number) + ":" +
                           std::to_string(minor_number) + "\n");
}

void test_parse_load_text() {
    LoadReading single = parse_load_text("NPU load: 42%\n");
    require(single.available, "single-core load must parse");
    require(single.cores == std::vector<int>({42}), "single-core value");

    LoadReading padded = parse_load_text("NPU load:  5%\n");
    require(padded.available && padded.cores == std::vector<int>({5}),
            "single-core padded value");

    LoadReading multi = parse_load_text(
        "NPU load: Core0:  0%, Core1: 15%, Core2: 100%,\n");
    require(multi.available, "three-core load must parse");
    require(multi.cores == std::vector<int>({0, 15, 100}),
            "three-core values");

    LoadReading compact = parse_load_text(
        "NPU load: Core0: 7%, Core1: 0%, Core2: 50%");
    require(compact.available && compact.cores == std::vector<int>({7, 0, 50}),
            "three-core compact values");

    const std::vector<std::string> invalid = {
        "",
        "42%",
        "NPU load: 101%",
        "NPU load: -1%",
        "NPU load: 42",
        "NPU load: Core0: 1%, Core2: 2%",
        "NPU load: Core0: 1%, Core0: 2%",
        "NPU load: Core0: 1%, Core1: 101%",
        "NPU load: Core0 1%",
    };
    for (const std::string& input : invalid) {
        const LoadReading reading = parse_load_text(input);
        require(!reading.available, "invalid load must be rejected: " + input);
        require(!reading.error.empty(), "invalid load must explain itself");
    }
}

void test_read_npu_load() {
    TempDir temp;
    MonitorPaths paths;
    paths.sysfs_root = (temp.path() / "sys").string();
    paths.dev_root = (temp.path() / "dev").string();
    paths.debugfs_root = (temp.path() / "debugfs").string();
    paths.proc_root = (temp.path() / "proc").string();

    const fs::path debugfs_load = temp.path() / "debugfs/rknpu/load";
    const fs::path proc_load = temp.path() / "proc/rknpu/load";

    const LoadReading missing = read_npu_load(paths);
    require(!missing.available && contains(missing.error, "未找到"),
            "missing load sources must report debugfs/procfs absence");

    put(debugfs_load, "NPU load:  7%\n");
    LoadReading single = read_npu_load(paths);
    require(single.available && single.cores == std::vector<int>({7}),
            "debugfs load read");

    fs::remove(debugfs_load);
    put(proc_load, "NPU load: Core0: 0%, Core1: 15%, Core2: 100%,\n");
    LoadReading fallback = read_npu_load(paths);
    require(fallback.available &&
                fallback.cores == std::vector<int>({0, 15, 100}),
            "procfs load fallback");

    fs::remove(proc_load);
    put(debugfs_load, "garbage\n");
    LoadReading malformed = read_npu_load(paths);
    require(!malformed.available && contains(malformed.error, "NPU load:"),
            "malformed debugfs load");

    if (::geteuid() != 0) {
        put(debugfs_load, "NPU load: 10%\n");
        if (::chmod(debugfs_load.c_str(), 0) == 0) {
            const LoadReading denied = read_npu_load(paths);
            (void)::chmod(debugfs_load.c_str(), 0600);
            require(!denied.available && contains(denied.error, "root"),
                    "unreadable debugfs load must mention root");
        }
    }
}

void test_discovery_and_metrics() {
    TempDir temp;
    MonitorPaths paths;
    const fs::path sysfs = temp.path() / "sys";
    paths.sysfs_root = sysfs.string();
    paths.dev_root = (temp.path() / "dev").string();
    paths.debugfs_root = (temp.path() / "debugfs").string();
    paths.proc_root = (temp.path() / "proc").string();

    add_drm_node(sysfs, "card0", "rockchip-drm",
                 "rockchip,display-subsystem", 226, 0);
    add_drm_node(sysfs, "card1", "RKNPU", "rockchip,rk3568-rknpu", 226, 1);
    add_drm_node(sysfs, "renderD129", "RKNPU", "rockchip,rk3568-rknpu", 226,
                 129);
    put(sysfs / "module/rknpu/version", "0.9.8\n");

    const fs::path platform = sysfs / "class/drm/card1/device";
    const fs::path devfreq = platform / "devfreq/fde40000.npu";
    put(devfreq / "cur_freq", "900000000\n");
    put(devfreq / "target_freq", "900000000\n");
    put(devfreq / "min_freq", "200000000\n");
    put(devfreq / "max_freq", "900000000\n");
    put(devfreq / "governor", "rknpu_ondemand\n");
    put(devfreq / "available_frequencies", "200000000 900000000\n");
    put(platform / "power/runtime_status", "active\n");

    put(sysfs / "class/thermal/thermal_zone0/type", "soc-thermal\n");
    put(sysfs / "class/thermal/thermal_zone0/temp", "40625\n");
    put(sysfs / "class/thermal/thermal_zone1/type", "gpu-thermal\n");
    put(sysfs / "class/thermal/thermal_zone1/temp", "38333\n");

    put(temp.path() / "debugfs/rknpu/volt", "850000\n");
    put(paths.proc_root + "/uptime", "1234.5 100.0\n");
    put(paths.proc_root + "/interrupts",
        "          CPU0       CPU1\n"
        "  38:       10          0     GICv3 183 Level     "
        "fde4b000.iommu, fde40000.npu\n"
        "  39:       99          0     GICv3 184 Level     fde60000.gpu\n");

    const DriverInfo driver = discover_rknpu(paths);
    require(driver.found, "RKNPU DRM node discovery");
    require(driver.name == "rknpu", "driver name");
    require(driver.version == "0.9.8", "driver version");
    require(driver.compatible == "rockchip,rk3568-rknpu",
            "driver compatible");
    require(driver.drm_nodes.size() == 2, "RKNPU DRM node count");
    require(driver.drm_nodes[0].name == "card1" &&
                driver.drm_nodes[1].name == "renderD129",
            "RKNPU DRM node ordering");
    require(driver.drm_nodes[0].has_rdev &&
                driver.drm_nodes[0].rdev == makedev(226, 1),
            "card1 device number");
    require(driver.drm_nodes[1].has_rdev &&
                driver.drm_nodes[1].rdev == makedev(226, 129),
            "renderD129 device number");
    require(!driver.platform_dir.empty() &&
                contains(driver.platform_dir, "card1/device"),
            "platform directory");
    require(driver.platform_name == "device", "platform device basename");
    require(!driver.devfreq_dir.empty(), "devfreq directory discovery");

    const FrequencyInfo frequency = read_frequency(driver, paths);
    require(frequency.available, "frequency availability");
    require(frequency.source == "devfreq", "frequency source");
    require(frequency.current_hz == 900000000ull, "current frequency");
    require(frequency.min_hz == 200000000ull, "minimum frequency");
    require(frequency.max_hz == 900000000ull, "maximum frequency");
    require(frequency.governor == "rknpu_ondemand", "governor");
    require(frequency.available_hz ==
                std::vector<unsigned long long>({200000000ull, 900000000ull}),
            "available frequencies");

    const std::vector<ThermalZone> zones = read_thermals(paths);
    require(zones.size() == 2, "thermal zone count");
    require(zones[0].type == "soc-thermal" &&
                std::fabs(zones[0].celsius - 40.625) < 1e-9,
            "thermal zone 0");
    require(zones[1].type == "gpu-thermal" &&
                std::fabs(zones[1].celsius - 38.333) < 1e-3,
            "thermal zone 1");

    const IrqInfo irq = read_irq(paths, "fde40000.npu");
    require(irq.matched && irq.count == 10 && irq.rate_per_second < 0.0,
            "rknpu IRQ line");
    const IrqInfo fallback_irq = read_irq(paths, "device");
    require(fallback_irq.matched && fallback_irq.count == 10,
            "npu token IRQ fallback");

    double volts = 0.0;
    require(read_voltage(paths, &volts), "debugfs voltage");
    require(std::fabs(volts - 0.85) < 1e-9, "voltage value");
    require(std::fabs(read_uptime_seconds(paths.proc_root) - 1234.5) < 1e-6,
            "uptime");

    fs::remove_all(sysfs / "class/drm");
    const DriverInfo absent = discover_rknpu(paths);
    require(!absent.found, "absent DRM must not be discovered");
}

void test_scan_processes() {
    TempDir temp;
    const fs::path proc_root = temp.path() / "proc";
    struct stat null_stat {};
    struct stat zero_stat {};
    require(::stat("/dev/null", &null_stat) == 0, "/dev/null must exist");
    require(::stat("/dev/zero", &zero_stat) == 0, "/dev/zero must exist");
    require(null_stat.st_rdev != zero_stat.st_rdev,
            "/dev/null and /dev/zero must differ");

    DrmNode node;
    node.name = "card1";
    node.rdev = null_stat.st_rdev;
    node.has_rdev = true;
    const std::vector<DrmNode> nodes = {node};

    add_process(proc_root, 100, "worker", 1000, 12, 3, 250,
                {"/dev/null", "/dev/zero", "/dev/null"});
    add_process(proc_root, 200, "idle", 1001, 7, 1, 100, {"/dev/zero"});

    const std::vector<ProcessRow> owners =
        scan_processes(nodes, proc_root.string(), false);
    require(owners.size() == 1, "only device owners in filtered scan");
    const ProcessRow& worker = owners[0];
    require(worker.pid == 100, "owner pid");
    require(worker.uid == 1000, "owner uid");
    require(worker.comm == "worker", "owner comm");
    require(worker.command == "worker --flag", "owner command line");
    require(worker.state == "S", "owner state");
    require(worker.npu_fds == 2, "owner NPU fd count");
    require(worker.npu_nodes == std::vector<std::string>({"card1"}),
            "owner NPU node deduplication");
    require(worker.cpu_ticks == 15, "owner CPU ticks");
    const unsigned long long page =
        static_cast<unsigned long long>(::sysconf(_SC_PAGESIZE));
    require(worker.rss_bytes == 250ull * page, "owner RSS");

    const std::vector<ProcessRow> all =
        scan_processes(nodes, proc_root.string(), true);
    require(all.size() == 2, "all accessible processes");
    require(all[0].pid == 100 && all[1].pid == 200, "pid ordering");
    require(all[1].npu_fds == 0 && all[1].npu_nodes.empty(),
            "non-owner has no NPU descriptors");
    require(all[1].comm == "idle" && all[1].uid == 1001,
            "non-owner metadata");
}

void test_json_escape_and_render() {
    require(json_escape("plain") == "plain", "plain JSON escape");
    require(json_escape("a\"b\\c\n\x01") == "a\\\"b\\\\c\\n\\u0001",
            "JSON control and quote escape");

    Snapshot snapshot;
    snapshot.driver.found = true;
    snapshot.driver.version = "0.9.8";
    snapshot.driver.compatible = "rockchip,rk3588-rknpu";
    snapshot.driver.platform_name = "fda00000.npu";
    DrmNode card;
    card.name = "card1";
    card.path = "/dev/dri/card1";
    snapshot.driver.drm_nodes.push_back(card);
    snapshot.load.error = "需要 root 权限读取 /sys/kernel/debug/rknpu/load";

    snapshot.frequency.available = true;
    snapshot.frequency.source = "devfreq";
    snapshot.frequency.current_hz = 900000000ull;
    snapshot.frequency.min_hz = 200000000ull;
    snapshot.frequency.max_hz = 900000000ull;
    snapshot.frequency.governor = "rknpu_ondemand";
    snapshot.voltage_available = true;
    snapshot.voltage_volts = 0.85;
    snapshot.power_status = "active";
    snapshot.irq.matched = true;
    snapshot.irq.count = 4514;
    snapshot.irq.rate_per_second = -1.0;
    snapshot.thermal_zones.push_back({"soc-thermal", 40.625});
    snapshot.thermal_zones.push_back({"gpu-thermal", 38.333});

    snapshot.processes_scanned = true;
    snapshot.processes_include_all = false;
    snapshot.process_limit = 20;
    snapshot.process_total = 2;
    ProcessRow process;
    process.pid = 123;
    process.uid = 1000;
    process.comm = "worker";
    process.command = "worker --flag \"x\"";
    process.state = "S";
    process.npu_fds = 2;
    process.npu_nodes = {"card1"};
    process.cpu_percent = 12.3;
    process.rss_bytes = 120ull * 1024ull * 1024ull;
    snapshot.processes.push_back(process);

    RenderOptions options;
    options.width = 80;
    options.color = false;
    const std::string text = render_snapshot(snapshot, options);
    require(contains(text, "NPU load (1s window): n/a"),
            "render unavailable load");
    require(contains(text, "需要 root 权限读取"),
            "render root hint");
    require(contains(text, "freq 900 MHz (range 200-900)"),
            "render frequency");
    require(contains(text, "governor rknpu_ondemand"),
            "render governor");
    require(contains(text, "volt 0.850 V"), "render voltage");
    require(contains(text, "IRQ n/a (total 4514)"), "render IRQ total");
    require(contains(text, "soc-thermal 40.6°C"), "render thermal");
    require(contains(text, "worker --flag"), "render command");
    require(contains(text, "120.0M"), "render RSS");

    const std::string json = snapshot_to_json(snapshot);
    require(contains(json, "\"cores_percent\": []"),
            "JSON unavailable cores");
    require(contains(json, "\"average_percent\": null"),
            "JSON unavailable average");
    require(contains(json, "\"rate_per_second\": null"),
            "JSON unknown IRQ rate");
    require(contains(json, "\"scope\": \"npu_clients\""), "JSON scope");
    require(contains(json, "\"pid\": 123"), "JSON process pid");
    require(contains(json, "\"npu_fds\": 2"), "JSON process fds");
    require(contains(json, "\"cmdline\": \"worker --flag \\\"x\\\"\""),
            "JSON command escape");
    require(contains(json, "\"type\": \"soc-thermal\""),
            "JSON thermal zone");
    require(contains(json, "\"total\": 2"), "JSON process total");
    require(contains(json, "\"runtime_status\": \"active\""),
            "JSON power status");
}

void test_sampler_integration() {
    TempDir temp;
    MonitorPaths paths;
    const fs::path sysfs = temp.path() / "sys";
    paths.sysfs_root = sysfs.string();
    paths.dev_root = (temp.path() / "dev").string();
    paths.debugfs_root = (temp.path() / "debugfs").string();
    paths.proc_root = (temp.path() / "proc").string();

    struct stat null_stat {};
    require(::stat("/dev/null", &null_stat) == 0, "/dev/null must exist");

    add_drm_node(sysfs, "card1", "RKNPU", "rockchip,rk3568-rknpu",
                 static_cast<unsigned int>(major(null_stat.st_rdev)),
                 static_cast<unsigned int>(minor(null_stat.st_rdev)));
    put(sysfs / "module/rknpu/version", "0.9.8\n");
    const fs::path platform = sysfs / "class/drm/card1/device";
    put(platform / "devfreq/fde40000.npu/cur_freq", "900000000\n");
    put(platform / "devfreq/fde40000.npu/min_freq", "200000000\n");
    put(platform / "devfreq/fde40000.npu/max_freq", "900000000\n");
    put(platform / "devfreq/fde40000.npu/governor", "rknpu_ondemand\n");
    put(platform / "power/runtime_status", "suspended\n");
    put(sysfs / "class/thermal/thermal_zone0/type", "soc-thermal\n");
    put(sysfs / "class/thermal/thermal_zone0/temp", "40000\n");
    put(temp.path() / "debugfs/rknpu/load",
        "NPU load: Core0: 10%, Core1: 20%, Core2: 30%,\n");
    put(paths.proc_root + "/uptime", "1234.5 100.0\n");
    put(paths.proc_root + "/interrupts",
        "  38:       10     GICv3 183 Level     fda00000.npu\n");
    add_process(paths.proc_root, 100, "worker", 1000, 12, 3, 250,
                {"/dev/null"});

    Sampler sampler(paths);
    require(sampler.driver().found, "sampler discovers RKNPU");
    SampleOptions options;
    options.include_processes = true;
    options.include_all_processes = false;
    options.process_limit = 20;
    const Snapshot snapshot = sampler.sample(options);
    require(snapshot.load.available &&
                snapshot.load.cores == std::vector<int>({10, 20, 30}),
            "sampler load");
    require(snapshot.frequency.available, "sampler frequency");
    require(snapshot.processes_scanned && snapshot.processes.size() == 1 &&
                snapshot.processes[0].pid == 100,
            "sampler processes");
    require(snapshot.irq.matched && snapshot.irq.count == 10,
            "sampler IRQ");
    require(snapshot.thermal_zones.size() == 1 &&
                snapshot.thermal_zones[0].type == "soc-thermal",
            "sampler thermal");

    RenderOptions render_options;
    render_options.width = 100;
    const std::string text = render_snapshot(snapshot, render_options);
    require(contains(text, "Core0") && contains(text, "Core2"),
            "render per-core load");
    require(contains(text, " 10%") && contains(text, " 30%"),
            "render per-core percentages");
    require(contains(text, "worker"), "render sampler process");

    const std::string json = snapshot_to_json(snapshot);
    require(contains(json, "\"cores_percent\": [10, 20, 30]"),
            "JSON per-core load");
    require(contains(json, "\"average_percent\": 20.00"),
            "JSON average load");
    require(contains(json, "\"limit\": 20"), "JSON process limit");

    options.include_processes = false;
    const Snapshot hidden = sampler.sample(options);
    require(!hidden.processes_scanned, "process scan can be disabled");
    const std::string hidden_json = snapshot_to_json(hidden);
    require(contains(hidden_json, "\"scanned\": false") &&
                contains(hidden_json, "\"scope\": \"disabled\""),
            "JSON disabled process scan");
    require(!contains(render_snapshot(hidden, render_options), "Processes -"),
            "render omits disabled process table");
}

}  // namespace

int main() {
    try {
        test_parse_load_text();
        test_read_npu_load();
        test_discovery_and_metrics();
        test_scan_processes();
        test_json_escape_and_render();
        test_sampler_integration();
    } catch (const std::exception& error) {
        std::cerr << "test_npu_monitor failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

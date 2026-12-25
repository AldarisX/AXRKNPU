// npu_monitor.cpp - kernel-backed RKNPU telemetry used by rknpu_top
#include "npu_monitor.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <iomanip>
#include <limits>
#include <pwd.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <utility>

namespace rknpu_top {

namespace {

constexpr std::size_t kMaxFileBytes = 8u * 1024u * 1024u;
constexpr std::size_t kMaxCommandBytes = 2048u;

std::string join_path(std::string base, const std::string& leaf) {
    if (!base.empty() && base.back() == '/') {
        base.pop_back();
    }
    return base + "/" + leaf;
}

std::string basename_of(const std::string& path) {
    std::string stripped = path;
    while (stripped.size() > 1 && stripped.back() == '/') {
        stripped.pop_back();
    }
    const std::size_t slash = stripped.rfind('/');
    if (slash == std::string::npos) {
        return stripped;
    }
    return stripped.substr(slash + 1);
}

std::string trim(const std::string& value) {
    std::size_t begin = 0;
    while (begin < value.size() &&
           std::isspace(static_cast<unsigned char>(value[begin])) != 0) {
        ++begin;
    }
    std::size_t end = value.size();
    while (end > begin &&
           std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) {
        --end;
    }
    return value.substr(begin, end - begin);
}

std::string lowercase(std::string value) {
    for (char& c : value) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

bool is_digits(const std::string& value) {
    if (value.empty()) {
        return false;
    }
    for (char c : value) {
        if (std::isdigit(static_cast<unsigned char>(c)) == 0) {
            return false;
        }
    }
    return true;
}

bool read_file(const std::string& path, std::string* out, int* error = nullptr) {
    out->clear();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (error != nullptr) {
            *error = errno;
        }
        return false;
    }
    bool ok = true;
    char buffer[4096];
    while (true) {
        const ssize_t count = ::read(fd, buffer, sizeof(buffer));
        if (count > 0) {
            out->append(buffer, static_cast<std::size_t>(count));
            if (out->size() > kMaxFileBytes) {
                ok = false;
                if (error != nullptr) {
                    *error = EFBIG;
                }
                break;
            }
        } else if (count == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            ok = false;
            if (error != nullptr) {
                *error = errno;
            }
            break;
        }
    }
    ::close(fd);
    return ok;
}

bool read_trimmed(const std::string& path, std::string* out, int* error = nullptr) {
    std::string raw;
    if (!read_file(path, &raw, error)) {
        return false;
    }
    *out = trim(raw);
    return true;
}

bool parse_u64_strict(const std::string& text, unsigned long long* value) {
    const std::string trimmed = trim(text);
    if (trimmed.empty() || trimmed[0] == '-') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(trimmed.c_str(), &end, 10);
    if (errno == ERANGE || end == trimmed.c_str()) {
        return false;
    }
    while (*end != '\0' &&
           std::isspace(static_cast<unsigned char>(*end)) != 0) {
        ++end;
    }
    if (*end != '\0') {
        return false;
    }
    *value = parsed;
    return true;
}

bool parse_i64_strict(const std::string& text, long long* value) {
    const std::string trimmed = trim(text);
    if (trimmed.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(trimmed.c_str(), &end, 10);
    if (errno == ERANGE || end == trimmed.c_str()) {
        return false;
    }
    while (*end != '\0' &&
           std::isspace(static_cast<unsigned char>(*end)) != 0) {
        ++end;
    }
    if (*end != '\0') {
        return false;
    }
    *value = parsed;
    return true;
}

bool read_u64_file(const std::string& path, unsigned long long* value,
                   int* error = nullptr) {
    std::string text;
    if (!read_file(path, &text, error)) {
        return false;
    }
    return parse_u64_strict(text, value);
}

bool parse_dev(const std::string& text, dev_t* value) {
    const std::string trimmed = trim(text);
    const std::size_t colon = trimmed.find(':');
    if (colon == std::string::npos) {
        return false;
    }
    unsigned long long major_value = 0;
    unsigned long long minor_value = 0;
    if (!parse_u64_strict(trimmed.substr(0, colon), &major_value) ||
        !parse_u64_strict(trimmed.substr(colon + 1), &minor_value)) {
        return false;
    }
    if (major_value > std::numeric_limits<unsigned int>::max() ||
        minor_value > std::numeric_limits<unsigned int>::max()) {
        return false;
    }
    *value = makedev(static_cast<unsigned int>(major_value),
                     static_cast<unsigned int>(minor_value));
    return true;
}

std::string resolve_real(const std::string& path) {
    char* resolved = ::realpath(path.c_str(), nullptr);
    if (resolved == nullptr) {
        return path;
    }
    std::string result(resolved);
    std::free(resolved);
    return result;
}

std::vector<std::string> list_dir(const std::string& path) {
    std::vector<std::string> names;
    DIR* dir = ::opendir(path.c_str());
    if (dir == nullptr) {
        return names;
    }
    while (dirent* entry = ::readdir(dir)) {
        std::string name(entry->d_name);
        if (name == "." || name == "..") {
            continue;
        }
        names.push_back(std::move(name));
    }
    ::closedir(dir);
    std::sort(names.begin(), names.end());
    return names;
}

bool is_drm_node_name(const std::string& name) {
    if (name.size() > 4 && name.compare(0, 4, "card") == 0) {
        return is_digits(name.substr(4));
    }
    if (name.size() > 7 && name.compare(0, 7, "renderD") == 0) {
        return is_digits(name.substr(7));
    }
    return false;
}

std::string normalize_version(std::string text) {
    text = trim(text);
    for (std::size_t i = text.size(); i > 0; --i) {
        if (text[i - 1] == 'v' && i < text.size() &&
            std::isdigit(static_cast<unsigned char>(text[i])) != 0) {
            return text.substr(i);
        }
    }
    return text;
}

bool parse_decimal_at(const std::string& text, std::size_t* pos,
                      unsigned long long* value) {
    std::size_t i = *pos;
    while (i < text.size() &&
           std::isspace(static_cast<unsigned char>(text[i])) != 0) {
        ++i;
    }
    if (i >= text.size() ||
        std::isdigit(static_cast<unsigned char>(text[i])) == 0) {
        return false;
    }
    unsigned long long parsed = 0;
    while (i < text.size() &&
           std::isdigit(static_cast<unsigned char>(text[i])) != 0) {
        parsed = parsed * 10u + static_cast<unsigned long long>(text[i] - '0');
        if (parsed > 1000000u) {
            return false;
        }
        ++i;
    }
    *pos = i;
    *value = parsed;
    return true;
}

std::string format_fixed(double value, int precision) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

std::string format_mhz(unsigned long long hz) {
    const double mhz = static_cast<double>(hz) / 1.0e6;
    if (hz % 1000000ull == 0) {
        char buffer[64];
        std::snprintf(buffer, sizeof(buffer), "%.0f", mhz);
        return buffer;
    }
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.1f", mhz);
    return buffer;
}

std::string format_rss(unsigned long long bytes) {
    char buffer[64];
    if (bytes < 1024u) {
        std::snprintf(buffer, sizeof(buffer), "%lluB", bytes);
    } else if (bytes < 1024u * 1024u) {
        std::snprintf(buffer, sizeof(buffer), "%.1fK",
                      static_cast<double>(bytes) / 1024.0);
    } else if (bytes < 1024u * 1024u * 1024u) {
        std::snprintf(buffer, sizeof(buffer), "%.1fM",
                      static_cast<double>(bytes) / (1024.0 * 1024.0));
    } else {
        std::snprintf(buffer, sizeof(buffer), "%.2fG",
                      static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    }
    return buffer;
}

std::string format_uptime(double seconds) {
    long long total = 0;
    if (seconds > 0.0) {
        total = static_cast<long long>(seconds);
    }
    const long long days = total / 86400;
    total %= 86400;
    const long long hours = total / 3600;
    total %= 3600;
    const long long minutes = total / 60;
    const long long secs = total % 60;
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%lldd %02lld:%02lld:%02lld", days,
                  hours, minutes, secs);
    return buffer;
}

std::string format_local_timestamp(std::time_t timestamp) {
    if (timestamp <= 0) {
        return "-";
    }
    struct tm local{};
    if (::localtime_r(&timestamp, &local) == nullptr) {
        return "-";
    }
    char buffer[40];
    if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", &local) == 0) {
        return "-";
    }
    return buffer;
}

std::string format_utc_timestamp(std::time_t timestamp) {
    if (timestamp <= 0) {
        timestamp = 0;
    }
    struct tm utc{};
    if (::gmtime_r(&timestamp, &utc) == nullptr) {
        return "1970-01-01T00:00:00Z";
    }
    char buffer[40];
    if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &utc) == 0) {
        return "1970-01-01T00:00:00Z";
    }
    return buffer;
}

std::string pad_left(const std::string& value, std::size_t width) {
    if (value.size() >= width) {
        return value;
    }
    return std::string(width - value.size(), ' ') + value;
}

std::string pad_right(const std::string& value, std::size_t width) {
    if (value.size() >= width) {
        return value;
    }
    return value + std::string(width - value.size(), ' ');
}

std::string truncate_for_width(const std::string& text, std::size_t max_bytes) {
    if (max_bytes == 0) {
        return "";
    }
    if (text.size() <= max_bytes) {
        return text;
    }
    if (max_bytes == 1) {
        return "~";
    }
    std::size_t end = max_bytes - 1;
    while (end > 0 &&
           (static_cast<unsigned char>(text[end]) & 0xc0u) == 0x80u) {
        --end;
    }
    return text.substr(0, end) + "~";
}

std::string lookup_user(unsigned int uid) {
    long buffer_size = ::sysconf(_SC_GETPW_R_SIZE_MAX);
    if (buffer_size <= 0) {
        buffer_size = 16384;
    }
    std::vector<char> buffer(static_cast<std::size_t>(buffer_size));
    struct passwd entry{};
    struct passwd* result = nullptr;
    const int rc = ::getpwuid_r(static_cast<uid_t>(uid), &entry, buffer.data(),
                                buffer.size(), &result);
    if (rc == 0 && result != nullptr && result->pw_name != nullptr) {
        return result->pw_name;
    }
    return std::to_string(uid);
}

std::string color_for(int percent) {
    if (percent >= 80) {
        return "\x1b[31m";
    }
    if (percent >= 50) {
        return "\x1b[33m";
    }
    return "\x1b[32m";
}

int clamp_percent(int percent) {
    return std::max(0, std::min(100, percent));
}

int average_load(const LoadReading& load) {
    if (!load.available || load.cores.empty()) {
        return 0;
    }
    long long sum = 0;
    for (int core : load.cores) {
        sum += core;
    }
    return static_cast<int>(
        std::lround(static_cast<double>(sum) /
                    static_cast<double>(load.cores.size())));
}

void append_bar(std::ostringstream& out, int percent, int width, bool color) {
    const int clamped = clamp_percent(percent);
    int filled = static_cast<int>(
        std::lround(static_cast<double>(clamped) * width / 100.0));
    filled = std::max(0, std::min(width, filled));
    out << '[';
    if (color) {
        out << color_for(clamped);
    }
    out << std::string(static_cast<std::size_t>(filled), '#');
    if (color) {
        out << "\x1b[0m";
    }
    out << std::string(static_cast<std::size_t>(width - filled), '-') << ']';
}

std::string json_string(const std::string& value) {
    return "\"" + json_escape(value) + "\"";
}

std::string json_optional_u64(bool available, unsigned long long value) {
    return available ? std::to_string(value) : "null";
}

std::string json_optional_double(bool available, double value, int precision) {
    return available ? format_fixed(value, precision) : "null";
}

struct ProcessStatFields {
    std::string state;
    long long utime = 0;
    long long stime = 0;
    long long rss_pages = 0;
};

bool parse_process_stat(const std::string& line, ProcessStatFields* fields) {
    const std::size_t close = line.rfind(')');
    if (close == std::string::npos || close + 1 >= line.size()) {
        return false;
    }
    std::istringstream stream(line.substr(close + 1));
    std::vector<std::string> tokens;
    std::string token;
    while (stream >> token) {
        tokens.push_back(std::move(token));
    }
    if (tokens.size() <= 21 || tokens[0].empty()) {
        return false;
    }
    long long utime = 0;
    long long stime = 0;
    long long rss_pages = 0;
    if (!parse_i64_strict(tokens[11], &utime) ||
        !parse_i64_strict(tokens[12], &stime) ||
        !parse_i64_strict(tokens[21], &rss_pages)) {
        return false;
    }
    if (utime < 0 || stime < 0 || rss_pages < 0) {
        return false;
    }
    fields->state = tokens[0].substr(0, 1);
    fields->utime = utime;
    fields->stime = stime;
    fields->rss_pages = rss_pages;
    return true;
}

bool read_process_uid(const std::string& pid_dir, unsigned int* uid) {
    std::string status;
    if (read_file(join_path(pid_dir, "status"), &status)) {
        std::istringstream stream(status);
        std::string line;
        while (std::getline(stream, line)) {
            if (line.rfind("Uid:", 0) != 0) {
                continue;
            }
            std::istringstream fields(line);
            std::string label;
            unsigned long long real_uid = 0;
            if (fields >> label >> real_uid &&
                real_uid <= std::numeric_limits<unsigned int>::max()) {
                *uid = static_cast<unsigned int>(real_uid);
                return true;
            }
        }
    }
    struct stat st{};
    if (::stat(pid_dir.c_str(), &st) == 0) {
        *uid = static_cast<unsigned int>(st.st_uid);
        return true;
    }
    return false;
}

std::string read_process_command(const std::string& pid_dir,
                                 const std::string& comm) {
    std::string raw;
    if (!read_file(join_path(pid_dir, "cmdline"), &raw) || raw.empty()) {
        return comm;
    }
    std::string joined;
    std::size_t start = 0;
    while (start < raw.size()) {
        std::size_t end = raw.find('\0', start);
        if (end == std::string::npos) {
            end = raw.size();
        }
        if (end > start) {
            if (!joined.empty()) {
                joined.push_back(' ');
            }
            joined.append(raw, start, end - start);
        }
        start = end + 1;
        if (joined.size() >= kMaxCommandBytes) {
            break;
        }
    }
    joined = trim(joined);
    if (joined.size() > kMaxCommandBytes) {
        joined.resize(kMaxCommandBytes);
    }
    return joined.empty() ? comm : joined;
}

}  // namespace

LoadReading parse_load_text(const std::string& text) {
    LoadReading result;
    const std::string input = trim(text);
    if (input.empty()) {
        result.error = "rknpu load 输出为空";
        return result;
    }
    const std::string marker = "NPU load:";
    const std::size_t marker_pos = input.find(marker);
    if (marker_pos == std::string::npos) {
        result.error = "rknpu load 输出缺少 \"NPU load:\" 前缀";
        return result;
    }
    const std::size_t values_pos = marker_pos + marker.size();

    // RK3588 form: "NPU load: Core0: 0%, Core1: 15%, Core2: 100%,"
    std::map<int, int> cores;
    std::size_t cursor = values_pos;
    while (true) {
        const std::size_t core_pos = input.find("Core", cursor);
        if (core_pos == std::string::npos) {
            break;
        }
        std::size_t i = core_pos + 4;
        unsigned long long core_index = 0;
        if (!parse_decimal_at(input, &i, &core_index)) {
            result.error = "无法解析 rknpu load 的 Core 序号";
            return result;
        }
        if (core_index > 32) {
            result.error = "rknpu load 的 Core 编号超出范围";
            return result;
        }
        while (i < input.size() &&
               std::isspace(static_cast<unsigned char>(input[i])) != 0) {
            ++i;
        }
        if (i >= input.size() || input[i] != ':') {
            result.error = "无法解析 rknpu load 的 Core 标签";
            return result;
        }
        ++i;
        unsigned long long percent = 0;
        if (!parse_decimal_at(input, &i, &percent) || percent > 100) {
            result.error = "rknpu load 的百分比无效";
            return result;
        }
        while (i < input.size() &&
               std::isspace(static_cast<unsigned char>(input[i])) != 0) {
            ++i;
        }
        if (i >= input.size() || input[i] != '%') {
            result.error = "rknpu load 的百分比缺少百分号";
            return result;
        }
        ++i;
        const int index = static_cast<int>(core_index);
        if (cores.find(index) != cores.end()) {
            result.error = "rknpu load 的 Core 编号重复";
            return result;
        }
        cores[index] = static_cast<int>(percent);
        cursor = i;
    }

    if (!cores.empty()) {
        const int last = cores.rbegin()->first;
        if (cores.size() != static_cast<std::size_t>(last + 1)) {
            result.error = "rknpu load 的 Core 编号不连续";
            return result;
        }
        result.cores.reserve(static_cast<std::size_t>(last + 1));
        for (int index = 0; index <= last; ++index) {
            result.cores.push_back(cores.at(index));
        }
        result.available = true;
        return result;
    }

    // RK356x form: "NPU load:  5%"
    std::size_t i = values_pos;
    unsigned long long percent = 0;
    if (!parse_decimal_at(input, &i, &percent) || percent > 100) {
        result.error = "rknpu load 的百分比无效";
        return result;
    }
    while (i < input.size() &&
           std::isspace(static_cast<unsigned char>(input[i])) != 0) {
        ++i;
    }
    if (i >= input.size() || input[i] != '%') {
        result.error = "rknpu load 的百分比缺少百分号";
        return result;
    }
    result.cores.push_back(static_cast<int>(percent));
    result.available = true;
    return result;
}

DriverInfo discover_rknpu(const MonitorPaths& paths) {
    DriverInfo info;
    info.name = "rknpu";
    info.debugfs_dir = join_path(paths.debugfs_root, "rknpu");

    const std::string drm_class = join_path(paths.sysfs_root, "class/drm");
    for (const std::string& name : list_dir(drm_class)) {
        if (!is_drm_node_name(name)) {
            continue;
        }
        const std::string entry = join_path(drm_class, name);
        std::string uevent;
        if (!read_file(join_path(entry, "device/uevent"), &uevent)) {
            continue;
        }
        std::string driver_name;
        std::string compatible;
        std::istringstream stream(uevent);
        std::string line;
        while (std::getline(stream, line)) {
            const std::size_t equals = line.find('=');
            if (equals == std::string::npos) {
                continue;
            }
            const std::string key = line.substr(0, equals);
            const std::string value = line.substr(equals + 1);
            if (key == "DRIVER") {
                driver_name = trim(value);
            } else if (key == "OF_COMPATIBLE_0") {
                compatible = trim(value);
            }
        }
        bool is_rknpu = lowercase(driver_name) == "rknpu" ||
                        lowercase(compatible).find("rknpu") != std::string::npos;
        if (!is_rknpu) {
            const std::string driver_link =
                resolve_real(join_path(entry, "device/driver"));
            is_rknpu = lowercase(basename_of(driver_link)) == "rknpu";
        }
        if (!is_rknpu) {
            continue;
        }

        DrmNode node;
        node.name = name;
        node.path = join_path(join_path(paths.dev_root, "dri"), name);
        std::string dev_text;
        if (read_file(join_path(entry, "dev"), &dev_text) &&
            parse_dev(dev_text, &node.rdev)) {
            node.has_rdev = true;
        } else {
            struct stat st{};
            if (::stat(node.path.c_str(), &st) == 0 && S_ISCHR(st.st_mode)) {
                node.rdev = st.st_rdev;
                node.has_rdev = true;
            }
        }
        info.drm_nodes.push_back(std::move(node));
        if (info.platform_dir.empty()) {
            info.platform_dir = resolve_real(join_path(entry, "device"));
            info.platform_name = basename_of(info.platform_dir);
            info.compatible = compatible;
        }
    }
    std::sort(info.drm_nodes.begin(), info.drm_nodes.end(),
              [](const DrmNode& a, const DrmNode& b) {
                  return a.name < b.name;
              });
    info.found = !info.drm_nodes.empty();

    if (info.found && info.compatible.empty() && !info.platform_dir.empty()) {
        std::string compatible;
        if (read_file(join_path(info.platform_dir, "of_node/compatible"),
                      &compatible)) {
            const std::size_t nul = compatible.find('\0');
            info.compatible =
                compatible.substr(0, nul == std::string::npos ? compatible.size()
                                                              : nul);
        }
    }

    std::string version;
    if (read_file(join_path(paths.sysfs_root, "module/rknpu/version"),
                  &version)) {
        info.version = normalize_version(version);
    }
    if (info.version.empty() &&
        read_file(join_path(info.debugfs_dir, "version"), &version)) {
        info.version = normalize_version(version);
    }

    if (!info.platform_dir.empty()) {
        const std::string devfreq_parent =
            join_path(info.platform_dir, "devfreq");
        for (const std::string& name : list_dir(devfreq_parent)) {
            const std::string candidate = join_path(devfreq_parent, name);
            struct stat st{};
            if (::stat(candidate.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                info.devfreq_dir = candidate;
                break;
            }
        }
        if (info.devfreq_dir.empty()) {
            const std::string devfreq_class =
                join_path(paths.sysfs_root, "class/devfreq");
            const std::string platform_real = resolve_real(info.platform_dir);
            for (const std::string& name : list_dir(devfreq_class)) {
                const std::string candidate = join_path(devfreq_class, name);
                if (resolve_real(join_path(candidate, "device")) ==
                    platform_real) {
                    info.devfreq_dir = candidate;
                    break;
                }
            }
        }
    }
    return info;
}

LoadReading read_npu_load(const MonitorPaths& paths) {
    const std::string debugfs_path =
        join_path(join_path(paths.debugfs_root, "rknpu"), "load");
    const std::string proc_path =
        join_path(join_path(paths.proc_root, "rknpu"), "load");
    std::string text;
    int debugfs_error = 0;
    int proc_error = 0;

    if (read_file(debugfs_path, &text, &debugfs_error)) {
        LoadReading parsed = parse_load_text(text);
        if (parsed.available) {
            return parsed;
        }
        const std::string first_error = parsed.error;
        if (read_file(proc_path, &text, &proc_error)) {
            LoadReading fallback = parse_load_text(text);
            if (fallback.available) {
                return fallback;
            }
            fallback.error =
                first_error + " (" + debugfs_path + "); " + proc_path + ": " +
                fallback.error;
            return fallback;
        }
        parsed.error = first_error + " (" + debugfs_path + ")";
        return parsed;
    }

    if (read_file(proc_path, &text, &proc_error)) {
        LoadReading fallback = parse_load_text(text);
        if (!fallback.available) {
            fallback.error += " (" + proc_path + ")";
        }
        return fallback;
    }

    LoadReading result;
    const int permission_error =
        (debugfs_error == EACCES || debugfs_error == EPERM)
            ? debugfs_error
            : ((proc_error == EACCES || proc_error == EPERM) ? proc_error : 0);
    if (permission_error != 0) {
        result.error =
            "需要 root 权限读取 " + debugfs_path + "（" +
            std::strerror(permission_error) +
            "）；非 root 时无法获得 NPU 利用率";
    } else if (debugfs_error == ENOENT && proc_error == ENOENT) {
        result.error =
            "未找到 " + debugfs_path + " 或 " + proc_path +
            "（rknpu 未启用 DEBUG_FS/PROC_FS，或 debugfs 未挂载）";
    } else {
        const int last_error =
            debugfs_error != ENOENT ? debugfs_error : proc_error;
        result.error =
            "无法读取 " + debugfs_path + ": " + std::strerror(last_error);
    }
    return result;
}

FrequencyInfo read_frequency(const DriverInfo& driver,
                             const MonitorPaths& paths) {
    FrequencyInfo info;
    if (!driver.devfreq_dir.empty()) {
        const std::string& dir = driver.devfreq_dir;
        unsigned long long current = 0;
        if (read_u64_file(join_path(dir, "cur_freq"), &current)) {
            info.available = true;
            info.source = "devfreq";
            info.current_hz = current;
            unsigned long long value = 0;
            if (read_u64_file(join_path(dir, "target_freq"), &value)) {
                info.target_hz = value;
            }
            if (read_u64_file(join_path(dir, "min_freq"), &value)) {
                info.min_hz = value;
            }
            if (read_u64_file(join_path(dir, "max_freq"), &value)) {
                info.max_hz = value;
            }
            std::string governor;
            if (read_trimmed(join_path(dir, "governor"), &governor)) {
                info.governor = governor;
            }
            std::string frequencies;
            if (read_file(join_path(dir, "available_frequencies"),
                          &frequencies)) {
                std::istringstream stream(frequencies);
                std::string token;
                while (stream >> token) {
                    unsigned long long hz = 0;
                    if (parse_u64_strict(token, &hz)) {
                        info.available_hz.push_back(hz);
                    }
                }
            }
        }
    }
    if (!info.available) {
        for (const std::string& candidate :
             {join_path(driver.debugfs_dir, "freq"),
              join_path(join_path(paths.proc_root, "rknpu"), "freq")}) {
            unsigned long long current = 0;
            if (read_u64_file(candidate, &current)) {
                info.available = true;
                info.source = "debugfs";
                info.current_hz = current;
                break;
            }
        }
    }
    return info;
}

bool read_voltage(const MonitorPaths& paths, double* volts) {
    if (volts == nullptr) {
        return false;
    }
    for (const std::string& candidate :
         {join_path(join_path(paths.debugfs_root, "rknpu"), "volt"),
          join_path(join_path(paths.proc_root, "rknpu"), "volt")}) {
        unsigned long long microvolts = 0;
        if (read_u64_file(candidate, &microvolts) && microvolts > 0) {
            *volts = static_cast<double>(microvolts) / 1.0e6;
            return true;
        }
    }
    return false;
}

std::vector<ThermalZone> read_thermals(const MonitorPaths& paths) {
    const std::string thermal_class =
        join_path(paths.sysfs_root, "class/thermal");
    std::vector<std::pair<unsigned long, ThermalZone>> found;
    for (const std::string& name : list_dir(thermal_class)) {
        const std::string prefix = "thermal_zone";
        if (name.rfind(prefix, 0) != 0 ||
            !is_digits(name.substr(prefix.size()))) {
            continue;
        }
        const unsigned long zone_index =
            std::strtoul(name.substr(prefix.size()).c_str(), nullptr, 10);
        const std::string zone_dir = join_path(thermal_class, name);
        std::string type;
        std::string temperature_text;
        if (!read_trimmed(join_path(zone_dir, "type"), &type) ||
            !read_trimmed(join_path(zone_dir, "temp"), &temperature_text)) {
            continue;
        }
        long long millidegrees = 0;
        if (!parse_i64_strict(temperature_text, &millidegrees)) {
            continue;
        }
        ThermalZone zone;
        zone.type = type;
        zone.celsius = static_cast<double>(millidegrees) / 1000.0;
        found.emplace_back(zone_index, std::move(zone));
    }
    std::sort(found.begin(), found.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<ThermalZone> result;
    result.reserve(found.size());
    for (auto& entry : found) {
        result.push_back(std::move(entry.second));
    }
    return result;
}

IrqInfo read_irq(const MonitorPaths& paths, const std::string& platform_name) {
    IrqInfo info;
    std::string text;
    if (!read_file(join_path(paths.proc_root, "interrupts"), &text)) {
        return info;
    }
    std::istringstream stream(text);
    std::string line;
    while (std::getline(stream, line)) {
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        std::istringstream tokens(line.substr(colon + 1));
        std::string token;
        unsigned long long counts = 0;
        bool numeric_phase = true;
        bool matched_line = false;
        while (tokens >> token) {
            if (numeric_phase) {
                errno = 0;
                char* end = nullptr;
                const unsigned long long count =
                    std::strtoull(token.c_str(), &end, 10);
                if (errno == 0 && end != token.c_str() && *end == '\0') {
                    counts += count;
                    continue;
                }
                numeric_phase = false;
            }
            const std::string lower_token = lowercase(token);
            if ((!platform_name.empty() &&
                 token.find(platform_name) != std::string::npos) ||
                lower_token.find("rknpu") != std::string::npos ||
                lower_token.find("npu") != std::string::npos) {
                matched_line = true;
            }
        }
        if (matched_line) {
            info.matched = true;
            info.count += counts;
        }
    }
    return info;
}

double read_uptime_seconds(const std::string& proc_root) {
    std::string text;
    if (!read_file(join_path(proc_root, "uptime"), &text)) {
        return 0.0;
    }
    std::istringstream stream(text);
    double seconds = 0.0;
    if (!(stream >> seconds) || seconds < 0.0) {
        return 0.0;
    }
    return seconds;
}

std::vector<ProcessRow> scan_processes(const std::vector<DrmNode>& nodes,
                                       const std::string& proc_root,
                                       bool include_all) {
    std::map<dev_t, std::string> rdev_names;
    for (const DrmNode& node : nodes) {
        if (node.has_rdev) {
            rdev_names.emplace(node.rdev, node.name);
        }
    }
    std::vector<ProcessRow> rows;
    const long page_size = ::sysconf(_SC_PAGESIZE);
    const unsigned long long page_bytes =
        page_size > 0 ? static_cast<unsigned long long>(page_size) : 4096ull;
    for (const std::string& entry : list_dir(proc_root)) {
        if (!is_digits(entry)) {
            continue;
        }
        errno = 0;
        char* pid_end = nullptr;
        const long pid_value = std::strtol(entry.c_str(), &pid_end, 10);
        if (errno != 0 || pid_end == entry.c_str() || *pid_end != '\0' ||
            pid_value <= 0 || pid_value > INT_MAX) {
            continue;
        }
        const int pid = static_cast<int>(pid_value);
        const std::string pid_dir = join_path(proc_root, entry);
        const std::string fd_dir = join_path(pid_dir, "fd");

        int npu_fds = 0;
        std::vector<std::string> used_nodes;
        DIR* dir = ::opendir(fd_dir.c_str());
        if (dir == nullptr) {
            // We cannot see this process's descriptors. Without root that is
            // expected for processes owned by other users; skip it rather
            // than misclassify it as an NPU owner.
            continue;
        }
        while (dirent* fd_entry = ::readdir(dir)) {
            if (fd_entry->d_name[0] == '.') {
                continue;
            }
            const std::string fd_path =
                join_path(fd_dir, std::string(fd_entry->d_name));
            struct stat st{};
            if (::stat(fd_path.c_str(), &st) != 0 || !S_ISCHR(st.st_mode)) {
                continue;
            }
            const auto found = rdev_names.find(st.st_rdev);
            if (found == rdev_names.end()) {
                continue;
            }
            ++npu_fds;
            if (std::find(used_nodes.begin(), used_nodes.end(),
                          found->second) == used_nodes.end()) {
                used_nodes.push_back(found->second);
            }
        }
        ::closedir(dir);
        if (npu_fds == 0 && !include_all) {
            continue;
        }

        std::string stat_text;
        if (!read_file(join_path(pid_dir, "stat"), &stat_text)) {
            continue;
        }
        ProcessStatFields fields;
        if (!parse_process_stat(stat_text, &fields)) {
            continue;
        }

        ProcessRow row;
        row.pid = pid;
        row.state = fields.state;
        row.cpu_ticks = fields.utime + fields.stime;
        row.rss_bytes =
            static_cast<unsigned long long>(fields.rss_pages) * page_bytes;
        row.npu_fds = npu_fds;
        row.npu_nodes = std::move(used_nodes);
        if (!read_trimmed(join_path(pid_dir, "comm"), &row.comm) ||
            row.comm.empty()) {
            row.comm = "?";
        }
        row.command = read_process_command(pid_dir, row.comm);
        read_process_uid(pid_dir, &row.uid);
        rows.push_back(std::move(row));
    }
    std::sort(rows.begin(), rows.end(),
              [](const ProcessRow& a, const ProcessRow& b) {
                  return a.pid < b.pid;
              });
    return rows;
}

Sampler::Sampler(MonitorPaths paths) : paths_(std::move(paths)) {
    driver_ = discover_rknpu(paths_);
}

Snapshot Sampler::sample(const SampleOptions& options) {
    const auto now = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    if (have_previous_sample_) {
        elapsed = std::chrono::duration<double>(now - previous_sample_time_).count();
        if (elapsed < 0.0) {
            elapsed = 0.0;
        }
    }

    Snapshot snapshot;
    snapshot.timestamp = std::time(nullptr);
    snapshot.driver = driver_;
    snapshot.uptime_seconds = read_uptime_seconds(paths_.proc_root);
    snapshot.load = read_npu_load(paths_);
    snapshot.frequency = read_frequency(driver_, paths_);
    snapshot.voltage_available = read_voltage(paths_, &snapshot.voltage_volts);
    if (!driver_.platform_dir.empty()) {
        std::string status;
        if (read_trimmed(join_path(driver_.platform_dir, "power/runtime_status"),
                         &status)) {
            snapshot.power_status = status;
        }
    }
    snapshot.irq = read_irq(paths_, driver_.platform_name);
    if (snapshot.irq.matched && have_previous_irq_ && elapsed > 0.0 &&
        snapshot.irq.count >= previous_irq_count_) {
        snapshot.irq.rate_per_second =
            static_cast<double>(snapshot.irq.count - previous_irq_count_) /
            elapsed;
    }
    snapshot.thermal_zones = read_thermals(paths_);

    snapshot.processes_scanned = options.include_processes;
    snapshot.processes_include_all = options.include_all_processes;
    snapshot.process_limit = options.process_limit;
    if (options.include_processes) {
        std::vector<ProcessRow> rows = scan_processes(
            driver_.drm_nodes, paths_.proc_root, options.include_all_processes);
        const long clock_tick = ::sysconf(_SC_CLK_TCK);
        const double ticks_per_second =
            clock_tick > 0 ? static_cast<double>(clock_tick) : 100.0;
        for (ProcessRow& row : rows) {
            double percent = -1.0;
            const auto previous = previous_cpu_ticks_.find(row.pid);
            if (have_previous_sample_ && elapsed > 0.0 &&
                previous != previous_cpu_ticks_.end()) {
                const long long delta = row.cpu_ticks - previous->second;
                if (delta >= 0) {
                    percent = static_cast<double>(delta) / ticks_per_second /
                              elapsed * 100.0;
                }
            }
            if (percent < 0.0 && snapshot.uptime_seconds > 0.0) {
                percent = static_cast<double>(row.cpu_ticks) /
                          ticks_per_second / snapshot.uptime_seconds * 100.0;
            }
            row.cpu_percent = percent;
        }

        previous_cpu_ticks_.clear();
        for (const ProcessRow& row : rows) {
            previous_cpu_ticks_.emplace(row.pid, row.cpu_ticks);
        }
        std::sort(rows.begin(), rows.end(),
                  [](const ProcessRow& a, const ProcessRow& b) {
                      if (a.cpu_percent != b.cpu_percent) {
                          return a.cpu_percent > b.cpu_percent;
                      }
                      if (a.rss_bytes != b.rss_bytes) {
                          return a.rss_bytes > b.rss_bytes;
                      }
                      return a.pid < b.pid;
                  });
        snapshot.process_total = rows.size();
        if (options.process_limit > 0 &&
            rows.size() > static_cast<std::size_t>(options.process_limit)) {
            rows.resize(static_cast<std::size_t>(options.process_limit));
        }
        snapshot.processes = std::move(rows);
    } else {
        previous_cpu_ticks_.clear();
    }

    if (snapshot.irq.matched) {
        previous_irq_count_ = snapshot.irq.count;
        have_previous_irq_ = true;
    }
    previous_sample_time_ = now;
    have_previous_sample_ = true;
    return snapshot;
}

std::string json_escape(const std::string& value) {
    std::string result;
    result.reserve(value.size() + 8);
    for (const unsigned char c : value) {
        switch (c) {
            case '"':
                result += "\\\"";
                break;
            case '\\':
                result += "\\\\";
                break;
            case '\b':
                result += "\\b";
                break;
            case '\f':
                result += "\\f";
                break;
            case '\n':
                result += "\\n";
                break;
            case '\r':
                result += "\\r";
                break;
            case '\t':
                result += "\\t";
                break;
            default:
                if (c < 0x20u) {
                    char buffer[8];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x",
                                  static_cast<unsigned int>(c));
                    result += buffer;
                } else {
                    result.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return result;
}

std::string render_snapshot(const Snapshot& snapshot,
                            const RenderOptions& options) {
    const int width = std::max(40, options.width);
    const bool color = options.color;
    std::ostringstream out;

    std::string header = "RKNPU top";
    if (!snapshot.driver.version.empty()) {
        header += "  |  rknpu " + snapshot.driver.version;
    }
    if (!snapshot.driver.compatible.empty()) {
        header += "  |  " + snapshot.driver.compatible;
    }
    header += "  |  " + format_local_timestamp(snapshot.timestamp);
    if (snapshot.uptime_seconds > 0.0) {
        header += "  |  up " + format_uptime(snapshot.uptime_seconds);
    }
    out << header << "\n";
    if (options.live) {
        out << "refresh " << format_fixed(options.refresh_seconds, 1)
            << "s  |  [q] quit\n";
    }
    out << "\n";

    const int bar_width = std::max(10, std::min(40, width - 34));
    if (snapshot.load.available && !snapshot.load.cores.empty()) {
        const int average = average_load(snapshot.load);
        out << pad_right("NPU", 6);
        append_bar(out, average, bar_width, color);
        out << ' ' << pad_left(std::to_string(average), 3)
            << "%   load over last 1s\n";
        if (snapshot.load.cores.size() > 1) {
            for (std::size_t i = 0; i < snapshot.load.cores.size(); ++i) {
                const int percent = snapshot.load.cores[i];
                out << pad_right("Core" + std::to_string(i), 6);
                append_bar(out, percent, bar_width, color);
                out << ' ' << pad_left(std::to_string(percent), 3) << "%\n";
            }
        }
    } else {
        out << "NPU load (1s window): n/a\n";
        if (!snapshot.load.error.empty()) {
            out << "  " << snapshot.load.error << "\n";
        }
    }

    std::ostringstream stats;
    bool have_stat = false;
    const auto add_stat = [&stats, &have_stat](const std::string& text) {
        if (have_stat) {
            stats << "   ";
        }
        have_stat = true;
        stats << text;
    };
    if (snapshot.frequency.available) {
        std::string frequency =
            "freq " + format_mhz(snapshot.frequency.current_hz) + " MHz";
        if (snapshot.frequency.min_hz > 0 && snapshot.frequency.max_hz > 0) {
            frequency += " (range " + format_mhz(snapshot.frequency.min_hz) +
                         "-" + format_mhz(snapshot.frequency.max_hz) + ")";
        }
        add_stat(frequency);
        if (!snapshot.frequency.governor.empty()) {
            add_stat("governor " + snapshot.frequency.governor);
        }
    } else {
        add_stat("freq n/a");
    }
    if (!snapshot.power_status.empty()) {
        add_stat("power " + snapshot.power_status);
    }
    if (snapshot.voltage_available) {
        add_stat("volt " + format_fixed(snapshot.voltage_volts, 3) + " V");
    }
    out << stats.str() << "\n";

    std::ostringstream misc;
    bool have_misc = false;
    if (snapshot.irq.matched) {
        misc << "IRQ ";
        if (snapshot.irq.rate_per_second >= 0.0) {
            misc << format_fixed(snapshot.irq.rate_per_second, 1) << "/s";
        } else {
            misc << "n/a";
        }
        misc << " (total " << snapshot.irq.count << ")";
        have_misc = true;
    }
    if (!snapshot.thermal_zones.empty()) {
        if (have_misc) {
            misc << "   ";
        }
        misc << "Temp ";
        for (std::size_t i = 0; i < snapshot.thermal_zones.size(); ++i) {
            if (i != 0) {
                misc << ", ";
            }
            misc << snapshot.thermal_zones[i].type << ' '
                 << format_fixed(snapshot.thermal_zones[i].celsius, 1)
                 << "°C";
        }
        have_misc = true;
    }
    if (have_misc) {
        out << misc.str() << "\n";
    }
    out << "\n";

    if (snapshot.processes_scanned) {
        const char* scope = snapshot.processes_include_all
                                ? "all processes"
                                : "RKNPU device owners";
        out << "Processes - " << scope;
        if (snapshot.process_total > snapshot.processes.size()) {
            out << " (" << snapshot.processes.size() << " of "
                << snapshot.process_total << " shown)";
        }
        out << "\n";
        out << "  NPU_FD = open RKNPU DRM fds; it is not NPU utilization\n";
        const std::size_t command_width =
            width > 56 ? static_cast<std::size_t>(width - 48) : 8;
        out << pad_left("PID", 7) << ' ' << pad_right("USER", 10) << ' '
            << pad_left("NPU_FD", 6) << ' ' << pad_left("%CPU", 6) << ' '
            << pad_left("RSS", 8) << ' ' << pad_right("STATE", 5) << ' '
            << "COMMAND\n";
        if (snapshot.processes.empty()) {
            out << "  (none)\n";
        } else {
            for (const ProcessRow& process : snapshot.processes) {
                const std::string user =
                    truncate_for_width(lookup_user(process.uid), 10);
                const std::string cpu =
                    process.cpu_percent >= 0.0
                        ? format_fixed(process.cpu_percent, 1)
                        : "-";
                const std::string command = process.command.empty()
                                                ? process.comm
                                                : process.command;
                out << pad_left(std::to_string(process.pid), 7) << ' '
                    << pad_right(user, 10) << ' '
                    << pad_left(std::to_string(process.npu_fds), 6) << ' '
                    << pad_left(cpu, 6) << ' '
                    << pad_left(format_rss(process.rss_bytes), 8) << ' '
                    << pad_right(process.state, 5) << ' '
                    << truncate_for_width(command, command_width) << '\n';
            }
            if (snapshot.process_total > snapshot.processes.size()) {
                out << "  ... "
                    << (snapshot.process_total - snapshot.processes.size())
                    << " more (raise --limit; 0 = unlimited)\n";
            }
        }
    }
    return out.str();
}

std::string snapshot_to_json(const Snapshot& snapshot) {
    std::ostringstream out;
    out << "{\n";
    out << "  \"tool\": \"rknpu_top\",\n";
    out << "  \"timestamp\": "
        << json_string(format_utc_timestamp(snapshot.timestamp)) << ",\n";
    out << "  \"timestamp_unix\": "
        << static_cast<long long>(snapshot.timestamp) << ",\n";
    out << "  \"uptime_seconds\": "
        << format_fixed(snapshot.uptime_seconds, 3) << ",\n";

    out << "  \"driver\": {\n";
    out << "    \"found\": " << (snapshot.driver.found ? "true" : "false")
        << ",\n";
    out << "    \"name\": " << json_string(snapshot.driver.name) << ",\n";
    out << "    \"version\": " << json_string(snapshot.driver.version)
        << ",\n";
    out << "    \"compatible\": " << json_string(snapshot.driver.compatible)
        << ",\n";
    out << "    \"platform_device\": "
        << json_string(snapshot.driver.platform_name) << ",\n";
    out << "    \"drm_nodes\": [";
    for (std::size_t i = 0; i < snapshot.driver.drm_nodes.size(); ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << json_string(snapshot.driver.drm_nodes[i].path);
    }
    out << "]\n  },\n";

    const bool load_available =
        snapshot.load.available && !snapshot.load.cores.empty();
    out << "  \"load\": {\n";
    out << "    \"available\": " << (load_available ? "true" : "false")
        << ",\n";
    out << "    \"window_ms\": 1000,\n";
    out << "    \"resolution_percent\": 1,\n";
    out << "    \"error\": ";
    if (snapshot.load.available || snapshot.load.error.empty()) {
        out << "null";
    } else {
        out << json_string(snapshot.load.error);
    }
    out << ",\n";
    out << "    \"cores_percent\": [";
    if (load_available) {
        for (std::size_t i = 0; i < snapshot.load.cores.size(); ++i) {
            if (i != 0) {
                out << ", ";
            }
            out << snapshot.load.cores[i];
        }
    }
    out << "],\n";
    out << "    \"average_percent\": ";
    if (load_available) {
        out << format_fixed(static_cast<double>(average_load(snapshot.load)), 2);
    } else {
        out << "null";
    }
    out << "\n  },\n";

    out << "  \"frequency\": {\n";
    out << "    \"available\": "
        << (snapshot.frequency.available ? "true" : "false") << ",\n";
    out << "    \"source\": " << json_string(snapshot.frequency.source)
        << ",\n";
    out << "    \"current_hz\": "
        << json_optional_u64(snapshot.frequency.available,
                             snapshot.frequency.current_hz)
        << ",\n";
    out << "    \"target_hz\": "
        << json_optional_u64(snapshot.frequency.target_hz != 0,
                             snapshot.frequency.target_hz)
        << ",\n";
    out << "    \"min_hz\": "
        << json_optional_u64(snapshot.frequency.min_hz != 0,
                             snapshot.frequency.min_hz)
        << ",\n";
    out << "    \"max_hz\": "
        << json_optional_u64(snapshot.frequency.max_hz != 0,
                             snapshot.frequency.max_hz)
        << ",\n";
    out << "    \"available_frequencies_hz\": [";
    for (std::size_t i = 0; i < snapshot.frequency.available_hz.size(); ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << snapshot.frequency.available_hz[i];
    }
    out << "],\n";
    out << "    \"governor\": " << json_string(snapshot.frequency.governor)
        << "\n  },\n";

    out << "  \"voltage\": {\n";
    out << "    \"available\": "
        << (snapshot.voltage_available ? "true" : "false") << ",\n";
    out << "    \"volts\": "
        << json_optional_double(snapshot.voltage_available,
                                snapshot.voltage_volts, 3)
        << "\n  },\n";

    out << "  \"power\": {\n";
    out << "    \"runtime_status\": ";
    if (snapshot.power_status.empty()) {
        out << "null";
    } else {
        out << json_string(snapshot.power_status);
    }
    out << "\n  },\n";

    out << "  \"irq\": {\n";
    out << "    \"matched\": " << (snapshot.irq.matched ? "true" : "false")
        << ",\n";
    out << "    \"count\": " << snapshot.irq.count << ",\n";
    out << "    \"rate_per_second\": "
        << json_optional_double(snapshot.irq.rate_per_second >= 0.0,
                                snapshot.irq.rate_per_second, 2)
        << "\n  },\n";

    out << "  \"thermal_zones\": [";
    for (std::size_t i = 0; i < snapshot.thermal_zones.size(); ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << "{\"type\": " << json_string(snapshot.thermal_zones[i].type)
            << ", \"celsius\": "
            << format_fixed(snapshot.thermal_zones[i].celsius, 3) << "}";
    }
    out << "],\n";

    const char* scope = "disabled";
    if (snapshot.processes_scanned) {
        scope = snapshot.processes_include_all ? "all" : "npu_clients";
    }
    out << "  \"processes\": {\n";
    out << "    \"scanned\": "
        << (snapshot.processes_scanned ? "true" : "false") << ",\n";
    out << "    \"scope\": " << json_string(scope) << ",\n";
    out << "    \"limit\": " << snapshot.process_limit << ",\n";
    out << "    \"total\": " << snapshot.process_total << ",\n";
    out << "    \"items\": [";
    if (!snapshot.processes.empty()) {
        out << "\n";
    }
    for (std::size_t i = 0; i < snapshot.processes.size(); ++i) {
        const ProcessRow& process = snapshot.processes[i];
        out << "      {\n";
        out << "        \"pid\": " << process.pid << ",\n";
        out << "        \"uid\": " << process.uid << ",\n";
        out << "        \"user\": " << json_string(lookup_user(process.uid))
            << ",\n";
        out << "        \"name\": " << json_string(process.comm) << ",\n";
        out << "        \"cmdline\": " << json_string(process.command)
            << ",\n";
        out << "        \"state\": " << json_string(process.state) << ",\n";
        out << "        \"npu_fds\": " << process.npu_fds << ",\n";
        out << "        \"npu_nodes\": [";
        for (std::size_t j = 0; j < process.npu_nodes.size(); ++j) {
            if (j != 0) {
                out << ", ";
            }
            out << json_string(process.npu_nodes[j]);
        }
        out << "],\n";
        out << "        \"cpu_percent\": "
            << json_optional_double(process.cpu_percent >= 0.0,
                                    process.cpu_percent, 2)
            << ",\n";
        out << "        \"rss_bytes\": " << process.rss_bytes << "\n";
        out << "      }";
        if (i + 1 < snapshot.processes.size()) {
            out << ",";
        }
        out << "\n";
    }
    if (!snapshot.processes.empty()) {
        out << "    ";
    }
    out << "]\n  }\n";
    out << "}\n";
    return out.str();
}

}  // namespace rknpu_top

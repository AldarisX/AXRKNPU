// rknpu_top.cpp - a top-like terminal monitor for the Rockchip NPU
#include "npu_monitor.hpp"

#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <string>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

namespace {

constexpr const char* kToolVersion = "0.1.0";

volatile sig_atomic_t g_stop = 0;

extern "C" void handle_stop_signal(int) {
    g_stop = 1;
}

struct Options {
    double delay = 1.0;
    bool once = false;
    bool json = false;
    bool all_processes = false;
    bool no_processes = false;
    bool no_color = false;
    bool show_help = false;
    bool show_version = false;
    int process_limit = 20;
};

void print_help() {
    std::printf(
        "rknpu_top - 类似 top 的 RKNPU 监控工具\n"
        "\n"
        "用法:\n"
        "  rknpu_top [选项]\n"
        "\n"
        "选项:\n"
        "  -d, --delay SEC    刷新间隔（秒，默认 1.0，允许 0.1..3600）\n"
        "      --once         采样一次并以文本输出后退出\n"
        "      --json         采样一次并输出 JSON 后退出\n"
        "      --all          进程表包含所有可访问进程（默认仅 RKNPU 设备持有者）\n"
        "      --no-procs     不扫描进程表\n"
        "      --limit N      进程表最多显示 N 行（默认 20；0 表示不限制）\n"
        "      --no-color     禁用 ANSI 颜色\n"
        "  -h, --help         显示本帮助\n"
        "  -V, --version      显示版本\n"
        "\n"
        "数据来源与限制:\n"
        "  * 利用率: /sys/kernel/debug/rknpu/load。驱动每 1 秒更新一次，分辨率 1%%；\n"
        "    该 debugfs 节点通常需要 root 才能读取。非 root 下显示 n/a，不会改用\n"
        "    devfreq 的 load（rknpu_ondemand 下它保持初始化时的 100%%，是陈旧值）。\n"
        "  * 频率: /sys/class/devfreq/*.npu/cur_freq；温度: /sys/class/thermal；\n"
        "    IRQ 计数: /proc/interrupts。\n"
        "  * 进程表只表示谁持有 RKNPU 的 /dev/dri 节点（NPU_FD 列），不是每进程\n"
        "    利用率：rknpu 驱动没有按进程统计 NPU 时间。非 root 只能看到当前用户\n"
        "    能访问的进程。\n"
        "\n"
        "示例:\n"
        "  sudo ./build/tools/rknpu_top\n"
        "  ./build/tools/rknpu_top --once\n"
        "  ./build/tools/rknpu_top --json\n"
        "  ./build/tools/rknpu_top --all --limit 30 -d 0.5\n");
}

void print_usage_error(const std::string& message) {
    std::fprintf(stderr, "rknpu_top: %s\n", message.c_str());
    std::fprintf(stderr, "使用 --help 查看用法。\n");
}

bool parse_delay(const std::string& text, double* delay) {
    if (text.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0' || !std::isfinite(value) ||
        value < 0.1 || value > 3600.0) {
        return false;
    }
    *delay = value;
    return true;
}

bool parse_limit(const std::string& text, int* limit) {
    if (text.empty() || text[0] == '-') {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0' || value < 0 ||
        value > 1000000) {
        return false;
    }
    *limit = static_cast<int>(value);
    return true;
}

bool parse_options(int argc, char** argv, Options* options, std::string* error) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            options->show_help = true;
            return true;
        }
        if (arg == "-V" || arg == "--version") {
            options->show_version = true;
            return true;
        }
        if (arg == "--once") {
            options->once = true;
            continue;
        }
        if (arg == "--json") {
            options->json = true;
            continue;
        }
        if (arg == "--all") {
            options->all_processes = true;
            continue;
        }
        if (arg == "--no-procs") {
            options->no_processes = true;
            continue;
        }
        if (arg == "--no-color") {
            options->no_color = true;
            continue;
        }
        if (arg == "-d" || arg == "--delay") {
            if (i + 1 >= argc) {
                *error = arg + " 需要一个秒数参数";
                return false;
            }
            if (!parse_delay(argv[++i], &options->delay)) {
                *error = "无效的刷新间隔（允许 0.1..3600 秒）";
                return false;
            }
            continue;
        }
        if (arg.rfind("--delay=", 0) == 0) {
            if (!parse_delay(arg.substr(8), &options->delay)) {
                *error = "无效的刷新间隔（允许 0.1..3600 秒）";
                return false;
            }
            continue;
        }
        if (arg == "--limit") {
            if (i + 1 >= argc) {
                *error = "--limit 需要一个非负整数参数";
                return false;
            }
            if (!parse_limit(argv[++i], &options->process_limit)) {
                *error = "无效的 --limit 值（允许 0..1000000）";
                return false;
            }
            continue;
        }
        if (arg.rfind("--limit=", 0) == 0) {
            if (!parse_limit(arg.substr(8), &options->process_limit)) {
                *error = "无效的 --limit 值（允许 0..1000000）";
                return false;
            }
            continue;
        }
        *error = "未知选项: " + arg;
        return false;
    }
    return true;
}

int terminal_width() {
    struct winsize size{};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_col > 0) {
        return static_cast<int>(size.ws_col);
    }
    return 80;
}

bool use_color(bool no_color) {
    if (no_color) {
        return false;
    }
    if (std::getenv("NO_COLOR") != nullptr) {
        return false;
    }
    const char* term = std::getenv("TERM");
    if (term != nullptr && std::strcmp(term, "dumb") == 0) {
        return false;
    }
    return ::isatty(STDOUT_FILENO) != 0;
}

bool write_all(int fd, const std::string& text) {
    std::size_t written = 0;
    while (written < text.size()) {
        const ssize_t count =
            ::write(fd, text.data() + written, text.size() - written);
        if (count > 0) {
            written += static_cast<std::size_t>(count);
        } else if (count < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

class TerminalSession {
public:
    TerminalSession(bool alt_screen, bool raw_input)
        : alt_screen_(alt_screen) {
        if (alt_screen_) {
            (void)write_all(STDOUT_FILENO, "\x1b[?1049h\x1b[?25l");
        }
        if (raw_input && ::isatty(STDIN_FILENO) != 0 &&
            ::tcgetattr(STDIN_FILENO, &saved_) == 0) {
            struct termios raw = saved_;
            raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
                raw_active_ = true;
            }
        }
    }

    TerminalSession(const TerminalSession&) = delete;
    TerminalSession& operator=(const TerminalSession&) = delete;

    ~TerminalSession() {
        if (raw_active_) {
            (void)::tcsetattr(STDIN_FILENO, TCSANOW, &saved_);
        }
        if (alt_screen_) {
            (void)write_all(STDOUT_FILENO, "\x1b[?25h\x1b[?1049l");
        }
    }

private:
    bool alt_screen_ = false;
    bool raw_active_ = false;
    struct termios saved_{};
};

void install_signal_handlers() {
    struct sigaction action{};
    action.sa_handler = handle_stop_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    (void)::sigaction(SIGINT, &action, nullptr);
    (void)::sigaction(SIGTERM, &action, nullptr);
}

// Wait until the next refresh deadline. Returns false when the user pressed q.
bool wait_for_next_frame(std::chrono::steady_clock::time_point deadline) {
    const bool stdin_tty = ::isatty(STDIN_FILENO) != 0;
    bool poll_stdin = stdin_tty;
    while (!g_stop) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return true;
        }
        const auto remaining =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        long long milliseconds = remaining.count();
        if (milliseconds <= 0) {
            return true;
        }
        if (milliseconds > 3600000) {
            milliseconds = 3600000;
        }
        if (!poll_stdin) {
            const int rc =
                ::poll(nullptr, 0, static_cast<int>(milliseconds));
            if (rc < 0 && errno == EINTR) {
                continue;
            }
            return true;
        }
        struct pollfd descriptor{};
        descriptor.fd = STDIN_FILENO;
        descriptor.events = POLLIN;
        const int rc =
            ::poll(&descriptor, 1, static_cast<int>(milliseconds));
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return true;
        }
        if (rc == 0) {
            return true;
        }
        if ((descriptor.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
            poll_stdin = false;
            continue;
        }
        if ((descriptor.revents & POLLIN) != 0) {
            char key = '\0';
            const ssize_t count = ::read(STDIN_FILENO, &key, 1);
            if (count == 0) {
                poll_stdin = false;
                continue;
            }
            if (count < 0) {
                if (errno == EINTR) {
                    continue;
                }
                poll_stdin = false;
                continue;
            }
            if (key == 'q' || key == 'Q') {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Options options;
    std::string error;
    if (!parse_options(argc, argv, &options, &error)) {
        print_usage_error(error);
        return 1;
    }
    if (options.show_help) {
        print_help();
        return 0;
    }
    if (options.show_version) {
        std::printf("rknpu_top %s\n", kToolVersion);
        return 0;
    }

    const bool terminal_out = ::isatty(STDOUT_FILENO) != 0;
    const bool live = !options.once && !options.json;
    if (live) {
        if (!terminal_out) {
            std::fprintf(stderr,
                         "rknpu_top: 标准输出不是终端，无法进入实时界面；请使用 "
                         "--once 或 --json。\n");
            return 1;
        }
        const char* term = std::getenv("TERM");
        if (term != nullptr && std::strcmp(term, "dumb") == 0) {
            std::fprintf(stderr,
                         "rknpu_top: TERM=dumb 不支持实时界面；请使用 --once 或 "
                         "--json。\n");
            return 1;
        }
    }

    rknpu_top::Sampler sampler;
    if (!sampler.driver().found) {
        std::fprintf(stderr,
                     "rknpu_top: 未发现 RKNPU DRM 设备（检查 /sys/class/drm 与 "
                     "/dev/dri；本工具只支持 Rockchip RKNPU）。\n");
        return 2;
    }

    rknpu_top::SampleOptions sample_options;
    sample_options.include_processes = !options.no_processes;
    sample_options.include_all_processes = options.all_processes;
    sample_options.process_limit = options.process_limit;

    const bool color = use_color(options.no_color);
    if (options.json) {
        const rknpu_top::Snapshot snapshot = sampler.sample(sample_options);
        const std::string output = rknpu_top::snapshot_to_json(snapshot);
        if (!write_all(STDOUT_FILENO, output)) {
            return 1;
        }
        return 0;
    }
    if (options.once) {
        const rknpu_top::Snapshot snapshot = sampler.sample(sample_options);
        rknpu_top::RenderOptions render_options;
        render_options.width = terminal_width();
        render_options.color = color;
        render_options.live = false;
        const std::string output =
            rknpu_top::render_snapshot(snapshot, render_options);
        if (!write_all(STDOUT_FILENO, output)) {
            return 1;
        }
        return 0;
    }

    install_signal_handlers();
    TerminalSession session(true, true);
    const auto delay =
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(options.delay));
    while (!g_stop) {
        const auto frame_start = std::chrono::steady_clock::now();
        const rknpu_top::Snapshot snapshot = sampler.sample(sample_options);
        rknpu_top::RenderOptions render_options;
        render_options.width = terminal_width();
        render_options.color = color;
        render_options.live = true;
        render_options.refresh_seconds = options.delay;
        std::string frame = "\x1b[H\x1b[2J";
        frame += rknpu_top::render_snapshot(snapshot, render_options);
        if (!write_all(STDOUT_FILENO, frame)) {
            break;
        }
        if (!wait_for_next_frame(frame_start + delay)) {
            break;
        }
    }
    return 0;
}

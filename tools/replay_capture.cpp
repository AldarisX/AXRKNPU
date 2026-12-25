// replay_capture.cpp - replay a captured vendor job with a fresh set of
// self-allocated buffers. This is a reverse-engineering tool, not a runtime
// path: it verifies the device/command foundation by replacing every address
// in a known-good command stream.
#include "rknpu/device.hpp"
#include "rknpu/error.hpp"

#include "access.hpp"
#include "state.hpp"
#include "uapi.hpp"

#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

namespace {

using rknpu::Buffer;
using rknpu::Device;
using rknpu::detail::BufferAccess;
using rknpu::detail::DeviceAccess;
using rknpu::detail::RknpuAction;
using rknpu::detail::RknpuSubmit;
using rknpu::detail::RknpuTask;

struct OldBo {
    unsigned index = 0;
    std::uint64_t dma = 0;
    std::uint64_t obj = 0;
    std::uint64_t size = 0;
};

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path.string());
    }
    in.seekg(0, std::ios::end);
    const std::streamoff length = in.tellg();
    in.seekg(0, std::ios::beg);
    if (length < 0) {
        throw std::runtime_error("cannot determine size of " + path.string());
    }
    std::vector<std::uint8_t> data(static_cast<std::size_t>(length));
    if (!data.empty()) {
        in.read(reinterpret_cast<char*>(data.data()), length);
    }
    require(static_cast<bool>(in), "cannot read " + path.string());
    return data;
}

std::vector<OldBo> parse_meta(const std::filesystem::path& path, int& task_array_bo) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path.string());
    }
    const std::regex bo_re(
        R"(bo idx=([0-9]+) handle=([0-9]+) dma=(0x[0-9a-fA-F]+) obj=(0x[0-9a-fA-F]+) size=([0-9]+))");
    std::vector<OldBo> bos;
    task_array_bo = -1;
    std::string line;
    while (std::getline(in, line)) {
        std::smatch match;
        if (std::regex_search(line, match, bo_re)) {
            OldBo bo;
            bo.index = static_cast<unsigned>(std::stoul(match[1].str()));
            bo.dma = std::stoull(match[3].str(), nullptr, 0);
            bo.obj = std::stoull(match[4].str(), nullptr, 0);
            bo.size = std::stoull(match[5].str());
            bos.push_back(bo);
        } else if (line.rfind("task_array_bo=", 0) == 0) {
            task_array_bo = std::stoi(line.substr(std::strlen("task_array_bo=")));
        }
    }
    require(!bos.empty(), "capture metadata contains no buffers");
    return bos;
}

struct AddressMap {
    const std::vector<OldBo>& old_bos;
    bool find(std::uint64_t address, std::size_t& index, std::uint64_t& offset) const {
        for (std::size_t i = 0; i < old_bos.size(); ++i) {
            const OldBo& bo = old_bos[i];
            if (address >= bo.dma && address - bo.dma < bo.size) {
                index = i;
                offset = address - bo.dma;
                return true;
            }
        }
        return false;
    }
    bool find_object(std::uint64_t object, std::size_t& index) const {
        for (std::size_t i = 0; i < old_bos.size(); ++i) {
            if (old_bos[i].obj == object) {
                index = i;
                return true;
            }
        }
        return false;
    }
};

bool is_address_register(std::uint64_t target, std::uint64_t reg) {
    if (target == 0x0201 && (reg == 0x1070 || reg == 0x1110)) return true;
    if (target == 0x1001 && reg == 0x4020) return true;
    if (target == 0x2001 && (reg == 0x5018 || reg == 0x5020)) return true;
    if (target == 0x0101 && reg == 0x0010) return true;
    return false;
}

std::uint64_t encode_word(std::uint64_t target, std::uint64_t value, std::uint64_t reg) {
    return (target << 48) | ((value & 0xffffffffull) << 16) | (reg & 0xffffu);
}

void reset_npu(const Device& device) {
    RknpuAction action{};
    action.flags = rknpu::detail::kActionReset;
    (void)::ioctl(DeviceAccess::fd(device), rknpu::detail::kIoctlAction, &action);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <capture-directory>\n", argv[0]);
        return 2;
    }
    try {
        const std::filesystem::path dir = argv[1];
        int task_array_bo = -1;
        const std::vector<OldBo> old_bos = parse_meta(dir / "meta.txt", task_array_bo);
        if (task_array_bo < 0) {
            throw std::runtime_error("capture metadata does not name task_array_bo");
        }
        require(static_cast<std::size_t>(task_array_bo) < old_bos.size(),
                "task_array_bo is outside the captured buffer list");

        std::vector<std::vector<std::uint8_t>> old_data;
        std::vector<std::vector<std::uint8_t>> old_post;
        for (const OldBo& bo : old_bos) {
            char name[32]{};
            std::snprintf(name, sizeof(name), "bo%02u.bin", bo.index);
            old_data.push_back(read_file(dir / name));
            require(old_data.back().size() == bo.size,
                    std::string("captured size mismatch for ") + name);
            std::snprintf(name, sizeof(name), "bo%02u.post.bin", bo.index);
            const std::filesystem::path post_path = dir / name;
            if (std::filesystem::exists(post_path)) {
                old_post.push_back(read_file(post_path));
            } else {
                old_post.emplace_back();
            }
        }

        std::vector<std::uint8_t> submit_bytes = read_file(dir / "submit.bin");
        require(submit_bytes.size() >= sizeof(RknpuSubmit),
                "submit.bin is too small for an RKNPU submit structure");
        RknpuSubmit submit{};
        std::memcpy(&submit, submit_bytes.data(), sizeof(submit));
        const std::uint32_t task_count = submit.task_number;
        std::size_t task_bo_index = 0;
        AddressMap map{old_bos};
        require(map.find_object(submit.task_obj_addr, task_bo_index),
                "submit task_obj_addr does not belong to a captured buffer");
        require(task_bo_index == static_cast<std::size_t>(task_array_bo),
                "task_array_bo disagrees with submit.task_obj_addr");
        require(task_count > 0, "captured submit has no tasks");
        require(static_cast<std::uint64_t>(task_count) * sizeof(RknpuTask) <=
                    old_bos[task_bo_index].size,
                "task array does not fit in its buffer");

        Device device = Device::open();
        std::vector<Buffer> new_bos;
        std::vector<std::uint64_t> new_dma;
        std::vector<std::uint64_t> new_obj;
        new_bos.reserve(old_bos.size());
        for (std::size_t i = 0; i < old_bos.size(); ++i) {
            const std::uint32_t flags =
                (i == task_bo_index) ? rknpu::detail::kMemKernelMapping : 0;
            Buffer buffer = DeviceAccess::allocate(
                device, static_cast<std::size_t>(old_bos[i].size), flags);
            require(buffer.size_bytes() >= old_bos[i].size,
                    "replacement buffer is smaller than the capture");
            buffer.write(old_data[i].data(), old_data[i].size());
            new_dma.push_back(BufferAccess::dma_address(buffer));
            new_obj.push_back(BufferAccess::object_address(buffer));
            new_bos.push_back(std::move(buffer));
        }

        const Buffer& task_buffer = new_bos[task_bo_index];
        std::vector<bool> has_commands(old_bos.size(), false);
        for (std::uint32_t i = 0; i < task_count; ++i) {
            const std::size_t desc_offset = static_cast<std::size_t>(i) * sizeof(RknpuTask);
            RknpuTask task{};
            std::memcpy(&task, old_data[task_bo_index].data() + desc_offset,
                        sizeof(task));
            require(task.regcfg_amount <= 0x100000,
                    "implausible register configuration length in task");

            std::size_t cmd_bo = 0;
            std::uint64_t cmd_offset = 0;
            require(map.find(task.regcmd_addr, cmd_bo, cmd_offset),
                    "task command address does not belong to a captured buffer");
            const std::size_t word_count =
                static_cast<std::size_t>(task.regcfg_amount) + 4;
            const std::size_t command_bytes = word_count * sizeof(std::uint64_t);
            require(cmd_offset <= old_bos[cmd_bo].size &&
                        command_bytes <= old_bos[cmd_bo].size - cmd_offset,
                    "task command extends past its captured buffer");
            has_commands[cmd_bo] = true;

            std::vector<std::uint64_t> words(word_count);
            std::memcpy(words.data(), old_data[cmd_bo].data() + cmd_offset,
                        command_bytes);
            for (std::size_t w = 0; w < words.size(); ++w) {
                const std::uint64_t word = words[w];
                const std::uint64_t target = word >> 48;
                const std::uint64_t reg = word & 0xffffu;
                if (!is_address_register(target, reg)) {
                    continue;
                }
                const std::uint64_t old_value = (word >> 16) & 0xffffffffull;
                // An address register that is not used by this task is zero.
                if (old_value == 0) {
                    continue;
                }
                std::size_t value_bo = 0;
                std::uint64_t value_offset = 0;
                if (!map.find(old_value, value_bo, value_offset)) {
                    std::fprintf(stderr,
                                 "warning: task %u reg 0x%llx contains 0x%llx outside the capture\n",
                                 i, static_cast<unsigned long long>(reg),
                                 static_cast<unsigned long long>(old_value));
                    continue;
                }
                const std::uint64_t new_value = new_dma[value_bo] + value_offset;
                require(new_value <= 0xffffffffull,
                        "replacement address no longer fits in a register value");
                words[w] = encode_word(target, new_value, reg);
            }

            const std::size_t new_command_offset =
                static_cast<std::size_t>(cmd_offset);
            const Buffer& command_buffer = new_bos[cmd_bo];
            for (std::size_t w = 0; w < words.size(); ++w) {
                const std::uint64_t word = words[w];
                command_buffer.write(&word, sizeof(word),
                                     new_command_offset + w * sizeof(std::uint64_t));
            }

            task.regcmd_addr = new_dma[cmd_bo] + cmd_offset;
            task_buffer.write(&task, sizeof(task), desc_offset);
        }

        submit.task_obj_addr = new_obj[task_bo_index];
        submit.fence_fd = -1;
        const int fd = DeviceAccess::fd(device);
        errno = 0;
        const int rc = ::ioctl(fd, rknpu::detail::kIoctlSubmit, &submit);
        if (rc != 0) {
            const int error = errno;
            reset_npu(device);
            throw std::runtime_error("RKNPU submit failed: " + std::string(std::strerror(error)));
        }
        std::printf("replayed %u tasks, hardware time %lld ns\n", task_count,
                    static_cast<long long>(submit.hw_elapse_time));

        bool all_match = true;
        for (std::size_t i = 0; i < old_bos.size(); ++i) {
            std::vector<std::uint8_t> now(old_data[i].size());
            new_bos[i].read(now.data(), now.size());
            // Command-bearing buffers legitimately differ at relocated address
            // fields, and the task buffer differs by construction.
            if (i == task_bo_index || has_commands[i] || old_post[i].empty()) {
                continue;
            }
            std::size_t differing = 0;
            std::size_t first = old_data[i].size();
            for (std::size_t b = 0; b < now.size(); ++b) {
                if (now[b] != old_post[i][b]) {
                    if (first == old_data[i].size()) first = b;
                    ++differing;
                }
            }
            std::printf("bo%02zu: %zu byte(s) differ from captured post-run data", i,
                        differing);
            if (differing != 0) {
                std::printf(", first at offset 0x%zx", first);
                all_match = false;
            }
            std::printf("\n");
        }
        if (!all_match) {
            std::fprintf(stderr,
                         "replay completed but data differs from the captured result\n");
            return 1;
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "replay failed: %s\n", error.what());
        return 1;
    }
}

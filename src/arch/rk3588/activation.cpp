#include "arch/rk3588/encoders.hpp"

#include "arch/rk3588/activation_tables.hpp"
#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace rknpu::arch::rk3588 {

using namespace rknpu::detail;

namespace {

constexpr std::uint64_t kAddressLimit = std::uint64_t{1} << 32;
constexpr std::uint32_t kLutEntries = 513u;

std::uint64_t checked_addr(const Buffer& buffer, const char* what) {
    if (!buffer.valid()) {
        throw Error(ErrorCode::InvalidState,
                    std::string("RK3588 ") + what + " buffer is not valid");
    }
    const std::uint64_t address = BufferAccess::dma_address(buffer);
    if (address == 0 || address >= kAddressLimit) {
        throw Error(ErrorCode::Unsupported,
                    std::string("RK3588 ") + what +
                        " buffer is outside the 32-bit command window");
    }
    return address;
}

void require_shape(std::uint32_t c, std::uint32_t h, std::uint32_t w,
                   const char* what) {
    if (c == 0 || h == 0 || w == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    std::string("RK3588 ") + what +
                        " dimensions must be non-zero");
    }
    if (c % 8u != 0 || c > 4096u) {
        throw Error(ErrorCode::Unsupported,
                    std::string("RK3588 ") + what +
                        " requires C % 8 == 0 and C <= 4096");
    }
    if (h > 8192u || w > 8192u) {
        throw Error(ErrorCode::Unsupported,
                    std::string("RK3588 ") + what +
                        " spatial dimensions exceed the 13-bit cube fields");
    }
}

RawTask base_task(std::vector<std::uint64_t> body, std::uint32_t mask) {
    RawTask task;
    task.body = std::move(body);
    task.op_idx = 1u;
    task.enable_mask = mask;
    task.int_mask = mask == 0x60u ? 0xc00u : 0x300u;
    task.int_clear = 0x1ffffu;
    task.op_enable = mask;
    return task;
}

std::vector<std::uint64_t> build_sigmoid_body(std::uint64_t input,
                                              std::uint64_t output,
                                              std::uint32_t h, std::uint32_t w,
                                              std::uint32_t c,
                                              std::uint16_t bn_mul = 0x6912u) {
    const std::uint32_t plane_stride = h * w * 16u;
    std::vector<std::uint64_t> body;
    body.reserve(69);
    auto d = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpu, reg, value));
    };
    auto r = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpuRdma, reg, value));
    };
    d(0x4004, 0x30u);
    r(0x5004, 0x30u);
    d(0x400c, 0x1e5u);
    d(0x4010, 0x48000002u);
    d(0x4014, 0u);
    d(0x4020, static_cast<std::uint32_t>(output));
    d(0x4024, plane_stride);
    d(0x4030, w - 1u);
    d(0x4034, h - 1u);
    d(0x4038, 0u);
    d(0x403c, ((c - 1u) << 16) | (c - 1u));
    d(0x4040, 0x53u);
    d(0x4044, 0u);
    d(0x4048, 0u);
    d(0x404c, 0u);
    d(0x4050, 2u);
    d(0x4054, 0u);
    d(0x4058, c - 1u);
    d(0x405c, ((h - 1u) << 16) | (w - 1u));
    d(0x4060, 0x20040u);
    d(0x4064, 0x80000000u);
    d(0x4068, static_cast<std::uint32_t>(bn_mul) << 16);
    d(0x406c, 0u);
    d(0x4070, 0x300u);
    d(0x4074, 0u);
    d(0x4078, 1u);
    d(0x407c, 0u);
    d(0x4080, 1u);
    d(0x4084, 0x10001u);
    d(0x4088, 0x0000f000u);
    for (std::uint32_t reg = 0x4090; reg <= 0x40acu; reg += 4u) {
        d(reg, 0u);
    }
    d(0x40c0, plane_stride);
    d(0x40c4, 0u);
    d(0x4100, 0u);
    d(0x4104, 0u);
    d(0x4108, 0x68u);
    d(0x410c, 0x50500u);
    d(0x4110, 0xffffc000u);
    d(0x4114, 0u);
    d(0x4118, 0u);
    d(0x411c, 0x4000u);
    d(0x4120, 0x5a43u);
    d(0x4124, 0x16u);
    d(0x4128, 0u);
    d(0x412c, 0u);
    r(0x500c, w - 1u);
    r(0x5010, h - 1u);
    r(0x5014, c - 1u);
    r(0x5018, static_cast<std::uint32_t>(input));
    r(0x501c, 0u);
    r(0x5020, 0u);
    r(0x5028, 0u);
    r(0x502c, 0u);
    r(0x5034, 1u);
    r(0x5038, 0u);
    r(0x5040, 0u);
    r(0x5044, 0x17849u);
    r(0x5048, 0u);
    r(0x504c, 0u);
    r(0x5064, 0u);
    r(0x5068, 0x01010101u);
    r(0x506c, 0u);
    return body;
}

void prepend_lut_table(std::vector<std::uint64_t>& body,
                       const std::uint32_t (*table)[513], bool le_only) {
    std::vector<std::uint64_t> prelude;
    prelude.reserve(4u + 514u);
    for (std::uint32_t tid = 0; tid < 2u; ++tid) {
        prelude.push_back(encode_register(kTargetDpu, 0x4100u,
                                          (2u | tid) << 16));
        const std::uint32_t entries =
            (le_only && tid == 1u) ? 1u : 513u;
        for (std::uint32_t i = 0; i < entries; ++i) {
            prelude.push_back(encode_register(kTargetDpu, 0x4104u,
                                              table[tid][i]));
        }
    }
    body.insert(body.begin(), prelude.begin(), prelude.end());
}

}  // namespace

namespace {

// Linear bias LUT for the negated row max: over the hardware index
// u in [-16384,16384], q(u) = 16384 + u/2 - 2. The input is -max, so u <= 0
// and only the LE table is needed; the table slope is +0.5. The generated
// bias is -max*K - 2*scale, which keeps the fused Exp2 LUT input strictly
// negative even after integer truncation.
struct LinearBiasTable {
    std::uint32_t values[2][513];
    LinearBiasTable() {
        for (std::int32_t i = 0; i < 513; ++i) {
            const std::int32_t u_le = -16384 + 32 * i;
            const std::int32_t u_lo = 32 * i;
            values[0][i] = static_cast<std::uint32_t>(16384 + u_le / 2 - 2);
            values[1][i] = static_cast<std::uint32_t>(16384 + u_lo / 2 - 2);
        }
    }
};

}  // namespace

const std::uint32_t (*linear_bias_lut())[513] {
    static const LinearBiasTable table;
    return table.values;
}

// le_only is for the softmax Exp2 table whose inputs are always <= 0.  It
// loads the full LE table and only the LO[0] boundary entry (the +0 input
// selects the LO side), halving the register writes with identical results.
void append_lut_loader(Program& program, std::uint64_t scratch_address,
                       const std::uint32_t tables[2][kLutEntries],
                       bool le_only) {
    if (scratch_address == 0 || scratch_address >= kAddressLimit) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 LUT loader scratch address is outside the 32-bit window");
    }
    std::vector<std::uint64_t> body;
    body.reserve(69u + 4u + 2u * (1u + kLutEntries));
    bool patched_dpu = false;
    bool patched_rdma = false;
    for (std::uint64_t word : kLutLoaderBody) {
        if (word == 0) {
            if (!patched_dpu) {
                body.push_back(encode_register(kTargetDpu, 0x4020,
                                               static_cast<std::uint32_t>(
                                                   scratch_address)));
                patched_dpu = true;
            } else if (!patched_rdma) {
                body.push_back(encode_register(kTargetDpuRdma, 0x5018,
                                               static_cast<std::uint32_t>(
                                                   scratch_address)));
                patched_rdma = true;
            } else {
                throw Error(ErrorCode::InvalidState,
                            "RK3588 LUT loader template has extra placeholders");
            }
        } else {
            body.push_back(word);
        }
    }
    if (!patched_dpu || !patched_rdma) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 LUT loader template is missing address placeholders");
    }
    for (std::uint32_t table = 0; table < 2u; ++table) {
        body.push_back(encode_register(kTargetDpu, 0x4100,
                                       (2u | table) << 16));
        const std::uint32_t entries =
            (le_only && table == 1u) ? 1u : kLutEntries;
        for (std::uint32_t i = 0; i < entries; ++i) {
            body.push_back(encode_register(kTargetDpu, 0x4104,
                                           tables[table][i]));
        }
    }
    const bool serial_loader =
        ProgramAccess::state(program).active_parallel_group == 0u;
    ProgramAccess::append(program, base_task(std::move(body), 0x18u));
    if (serial_loader) {
        ProgramAccess::state(program).core0_lut =
            static_cast<const void*>(tables);
    }
}

void append_linear_bias_task(Program& program, const Buffer& input,
                             const Buffer& output, std::uint32_t c,
                             std::uint16_t lut_bn_mul, std::uint32_t scale,
                             std::int32_t offset) {
    if (c == 0u || c % 8u != 0u || c > 4096u || lut_bn_mul == 0u) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 linear bias task shape or LUT multiplier is invalid");
    }
    if (!input.valid() || !output.valid()) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 linear bias task buffers are not valid");
    }
    constexpr std::uint64_t kLimit = std::uint64_t{1} << 32;
    const std::uint64_t in_addr = BufferAccess::dma_address(input);
    const std::uint64_t out_addr = BufferAccess::dma_address(output);
    if (in_addr == 0u || out_addr == 0u ||
        in_addr + static_cast<std::uint64_t>(c) * 2u > kLimit ||
        out_addr + static_cast<std::uint64_t>(c) * 4u > kLimit ||
        input.size_bytes() < static_cast<std::uint64_t>(c) * 2u ||
        output.size_bytes() < static_cast<std::uint64_t>(c) * 4u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 linear bias task buffer is outside the 32-bit window");
    }
    // build_sigmoid_body takes an FP16 Feature input and produces the LUT
    // output. Prepend the linear table access writes before the DPU wake
    // word, so the bias task loads its own table instead of requiring a
    // separate loader task.
    std::vector<std::uint64_t> body = build_sigmoid_body(
        in_addr, out_addr, 1u, 1u, c, lut_bn_mul);
    prepend_lut_table(body, linear_bias_lut(), true);
    // Override the output format and geometry for the compact FP32 vector:
    // C2=4, size_e=1, two surfaces per pixel, q*scale + offset. The linear
    // table slope is +0.5 q/index, so set the LE underflow slope (scale
    // 0x4000, shift 15) for max values beyond the table.
    body.push_back(encode_register(kTargetDpu, 0x4010u, 0xa8000002u));
    body.push_back(encode_register(kTargetDpu, 0x4050u, 0x126u));
    body.push_back(encode_register(kTargetDpu, 0x4024u, 16u));
    body.push_back(encode_register(kTargetDpu, 0x40c0u, 32u));
    body.push_back(encode_register(kTargetDpu, 0x4084u, scale & 0xffffu));
    body.push_back(encode_register(kTargetDpu, 0x4080u,
                                   static_cast<std::uint32_t>(offset)));
    body.push_back(encode_register(kTargetDpu, 0x4120u, 0x4000u));
    body.push_back(encode_register(kTargetDpu, 0x4124u, 0x0fu));
    ProgramAccess::retain(program, input);
    ProgramAccess::retain(program, output);
    ProgramAccess::append(program, base_task(std::move(body), 0x18u));
}

void append_fp32_to_fp16_convert(Program& program,
                                 const Buffer& intermediate,
                                 std::uint64_t intermediate_address,
                                 const Buffer& output,
                                 std::uint64_t output_address,
                                 std::uint32_t h, std::uint32_t w,
                                 std::uint32_t n, std::uint32_t plane_rows) {
    const std::uint32_t full_height = plane_rows != 0u ? plane_rows : h;
    const std::uint64_t plane_stride =
        static_cast<std::uint64_t>(full_height) * w * 16u;
    // The DPU_RDMA steps input surfaces by the task geometry plus this notch.
    // For a row band the geometry covers only the band, so the notch must
    // supply the rest of the two full FP32 planes consumed per FP16 group.
    const std::uint64_t band_plane =
        static_cast<std::uint64_t>(h) * w * 16u;
    if (band_plane > plane_stride) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 conversion band is taller than its plane");
    }
    const std::uint64_t notch = plane_stride * 2u - band_plane;
    if (plane_stride * 2u >= kAddressLimit || notch >= kAddressLimit ||
        intermediate_address + plane_stride >= kAddressLimit) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 FP32->FP16 conversion buffer is outside the 32-bit window");
    }
    const std::uint32_t width = w;
    const std::uint32_t height = h;
    std::vector<std::uint64_t> body;
    body.reserve(69);
    auto d = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpu, reg, value));
    };
    auto r = [&](std::uint32_t reg, std::uint32_t value) {
        body.push_back(encode_register(kTargetDpuRdma, reg, value));
    };
    d(0x4004, 0xeu);
    r(0x5004, 0xeu);
    d(0x400c, 0x800001e5u);
    d(0x4010, 0x54000005u);
    d(0x4014, 0u);
    d(0x4020, static_cast<std::uint32_t>(output_address));
    d(0x4024, static_cast<std::uint32_t>(plane_stride));
    d(0x4030, width - 1u);
    d(0x4034, height - 1u);
    d(0x4038, 0u);
    d(0x403c, ((n - 1u) << 16) | (n - 1u));
    d(0x4040, 0x42u);
    d(0x4044, 0u);
    d(0x4048, 0x22cd0000u);
    d(0x404c, 0u);
    d(0x4050, 2u);
    d(0x4054, 0u);
    d(0x4058, n - 1u);
    d(0x405c, ((height - 1u) << 16) | (width - 1u));
    d(0x4060, 0x42u);
    d(0x4064, 0u);
    d(0x4068, 0x22cd0000u);
    d(0x406c, 0u);
    d(0x4070, 0x383u);
    d(0x4074, 0u);
    d(0x4078, 1u);
    d(0x407c, 0u);
    d(0x4080, 0u);
    d(0x4084, 0x10001u);
    d(0x4088, 0u);
    for (std::uint32_t reg = 0x4090; reg <= 0x40acu; reg += 4u) {
        d(reg, 0u);
    }
    d(0x40c0, static_cast<std::uint32_t>(plane_stride));
    d(0x40c4, 0u);
    for (std::uint32_t reg = 0x4100; reg <= 0x412cu; reg += 4u) {
        d(reg, 0u);
    }
    r(0x500c, width - 1u);
    r(0x5010, height - 1u);
    r(0x5014, n - 1u);
    r(0x5018, static_cast<std::uint32_t>(intermediate_address));
    r(0x501c, 0u);
    r(0x5020, 0u);
    r(0x5028, 0u);
    r(0x502c, 0u);
    r(0x5034, 0x4000000cu);
    r(0x5038, static_cast<std::uint32_t>(intermediate_address + plane_stride));
    r(0x5040, static_cast<std::uint32_t>(plane_stride * 2u));
    r(0x5044, 0x2fba9u);
    r(0x5048, 0u);
    r(0x504c, static_cast<std::uint32_t>(notch));
    r(0x5064, 0u);
    r(0x5068, 0x01010101u);
    r(0x506c, static_cast<std::uint32_t>(notch));

    ProgramAccess::retain(program, intermediate);
    ProgramAccess::retain(program, output);
    ProgramAccess::append(program, base_task(std::move(body), 0x18u));
}

namespace {

struct ActivationAddresses {
    std::uint64_t input = 0;
    std::uint64_t output = 0;
};

ActivationAddresses activation_addresses(const ActivationJob& job) {
    if (job.input == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 activation buffers are required");
    }
    if (job.op != ActivationOp::Sigmoid && job.op != ActivationOp::Exp) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 activation supports Sigmoid and Exp only");
    }
    require_shape(job.c, job.h, job.w, "sigmoid");
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(job.c) * job.h * job.w * 2u;
    if (job.input->size_bytes() < bytes || job.output->size_bytes() < bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 sigmoid buffer is smaller than its logical feature");
    }
    const std::uint64_t input_address =
        checked_addr(*job.input, "sigmoid input");
    const std::uint64_t output_address =
        checked_addr(*job.output, "sigmoid output");
    if (input_address + bytes > kAddressLimit ||
        output_address + bytes > kAddressLimit) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 sigmoid buffer is outside the 32-bit command window");
    }
    return ActivationAddresses{input_address, output_address};
}

void append_activation_impl(Program& program, const ActivationJob& job,
                            const ActivationAddresses& addresses) {
    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.output);
    std::vector<std::uint64_t> body = build_sigmoid_body(
        addresses.input, addresses.output, job.h, job.w, job.c,
        job.lut_bn_mul != 0u ? job.lut_bn_mul : 0x6912u);
    if (job.lut_table != nullptr) {
        prepend_lut_table(body, job.lut_table, job.lut_le_only);
    }
    if (job.bn_bias != nullptr) {
        if (!job.bn_bias->valid()) {
            throw Error(ErrorCode::InvalidState,
                        "RK3588 activation BN bias buffer is not valid");
        }
        const std::uint64_t bias_addr = BufferAccess::dma_address(*job.bn_bias);
        if (bias_addr == 0u ||
            bias_addr + static_cast<std::uint64_t>(job.c) * 4u >= kAddressLimit) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 activation BN bias buffer is outside the 32-bit window");
        }
        // BN ALU source = NRDMA data use 1 (per-channel FP32).
        body.push_back(encode_register(kTargetDpu, 0x4060u, 0x20140u));
        body.push_back(encode_register(kTargetDpu, 0x4064u, 0u));
        body.push_back(encode_register(kTargetDpuRdma, 0x5028u, 2u));
        body.push_back(encode_register(kTargetDpuRdma, 0x502cu,
                                       static_cast<std::uint32_t>(bias_addr)));
        ProgramAccess::retain(program, *job.bn_bias);
    }
    ProgramAccess::append(program, base_task(std::move(body), 0x18u));
}

}  // namespace

void append_activation_task(Program& program, const ActivationJob& job) {
    const ActivationAddresses addresses = activation_addresses(job);
    ProgramAccess::state(program).job_flags = 1u;
    append_activation_impl(program, job, addresses);
}

bool encode_silu(Program& program, const Buffer& input, const Buffer& temp,
                 const Buffer& output, std::uint32_t c, std::uint32_t h,
                 std::uint32_t w) {
    if (c % 16u != 0u) {
        return false;
    }
    // Validate the full feature buffers first; per-band views are validated
    // again by append_activation_task and encode_elementwise.
    ActivationJob full;
    full.input = &input;
    full.output = &temp;
    full.c = c;
    full.h = h;
    full.w = w;
    full.op = ActivationOp::Sigmoid;
    (void)activation_addresses(full);
    full.output = &output;
    (void)activation_addresses(full);

    const ProgramState& state = ProgramAccess::state(program);
    std::uint32_t cores = 1u;
    if (state.device && state.device->architecture) {
        cores = std::max<std::uint32_t>(
            1u, state.device->architecture->profile().cores);
        if (state.core_limit != 0u) {
            cores = std::min(cores, std::max(1u, state.core_limit));
        }
    }
    const std::uint64_t elements =
        static_cast<std::uint64_t>(c) * h * w;
    const std::uint32_t units = c / 8u;
    // To keep each band's Sigmoid and Mul on the same core under the
    // round-robin task assignment, the band count must equal the core count.
    if (cores < 2u || cores > 3u || elements < 200u * 1024u || units < cores ||
        state.active_parallel_group != 0u ||
        !ProgramAccess::can_begin_parallel(program)) {
        return false;
    }

    struct SiluBand {
        std::uint32_t c0;
        std::uint32_t ct;
        Buffer input;
        Buffer temp;
        Buffer output;
    };
    std::vector<SiluBand> bands;
    bands.reserve(cores);
    const std::uint64_t plane_bytes =
        static_cast<std::uint64_t>(h) * w * 16u;
    std::uint32_t c0 = 0;
    for (std::uint32_t i = 0; i < cores; ++i) {
        const std::uint32_t count =
            units / cores + (i < units % cores ? 1u : 0u);
        const std::uint32_t ct = count * 8u;
        const std::uint64_t offset =
            static_cast<std::uint64_t>(c0 / 8u) * plane_bytes;
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(ct) * h * w * 2u;
        SiluBand band;
        band.c0 = c0;
        band.ct = ct;
        band.input = DeviceAccess::view(input, offset, bytes);
        band.temp = DeviceAccess::view(temp, offset, bytes);
        band.output = DeviceAccess::view(output, offset, bytes);
        bands.push_back(band);
        c0 += ct;
    }

    const std::uint64_t lut_scratch =
        ProgramAccess::lut_scratch_address(program, cores, 256u);
    ParallelScope parallel(program);
    for (std::uint32_t core = 0; core < cores; ++core) {
        append_lut_loader(
            program, lut_scratch + static_cast<std::uint64_t>(core) * 256u,
            kSigmoidLut);
    }
    // All Sigmoid tasks precede all Mul tasks, so round-robin assignment puts
    // each band's Sigmoid and Mul (and its core's LUT loader) in order on the
    // same core.
    for (SiluBand& band : bands) {
        ActivationJob sigmoid;
        sigmoid.input = &band.input;
        sigmoid.output = &band.temp;
        sigmoid.c = band.ct;
        sigmoid.h = h;
        sigmoid.w = w;
        sigmoid.op = ActivationOp::Sigmoid;
        append_activation_task(program, sigmoid);
    }
    for (SiluBand& band : bands) {
        ElementwiseJob mul;
        mul.input_a = &band.input;
        mul.input_b = &band.temp;
        mul.output = &band.output;
        mul.c = band.ct;
        mul.h = h;
        mul.w = w;
        mul.op = ElementwiseOp::Mul;
        encode_elementwise(program, mul);
    }
    return true;
}

void encode_activation(Program& program, const ActivationJob& job) {
    const ActivationAddresses addresses = activation_addresses(job);
    // Programs that touch the DPU LUT use PC-only submission on the vendor
    // runtime (flags 0x1); pairing the 0x30 S_POINTER values with ping-pong
    // submission hangs once another task follows the LUT task.
    ProgramAccess::state(program).job_flags = 1u;
    const std::uint32_t(*tables)[kLutEntries] =
        job.op == ActivationOp::Exp ? kExpLut : kSigmoidLut;

    // Large activations can be split into independent C2=8 channel bands,
    // one per participating core.  Each band gets its own LUT loader first;
    // with the loaders at the front of the parallel group every core has its
    // table loaded before the band task assigned to it runs.
    const ProgramState& state = ProgramAccess::state(program);
    std::uint32_t cores = 1u;
    if (state.device && state.device->architecture) {
        cores = std::max<std::uint32_t>(
            1u, state.device->architecture->profile().cores);
        if (state.core_limit != 0u) {
            cores = std::min(cores, std::max(1u, state.core_limit));
        }
    }
    const std::uint64_t elements =
        static_cast<std::uint64_t>(job.c) * job.h * job.w;
    const bool can_split =
        elements >= 200u * 1024u && job.c % 8u == 0u && cores >= 2u &&
        state.active_parallel_group == 0u &&
        ProgramAccess::can_begin_parallel(program);
    if (can_split) {
        const std::uint32_t units = job.c / 8u;
        const std::uint32_t ntiles = std::min<std::uint32_t>(3u, units);
        if (ntiles >= 2u) {
            const std::uint64_t plane_bytes =
                static_cast<std::uint64_t>(job.h) * job.w * 16u;
            const std::uint64_t lut_scratch =
                ProgramAccess::lut_scratch_address(program, cores, 256u);
            ParallelScope parallel(program);
            for (std::uint32_t core = 0; core < cores; ++core) {
                append_lut_loader(
                    program,
                    lut_scratch + static_cast<std::uint64_t>(core) * 256u,
                    tables);
            }
            std::uint32_t c0 = 0;
            for (std::uint32_t i = 0; i < ntiles; ++i) {
                const std::uint32_t unit_count =
                    units / ntiles + (i < units % ntiles ? 1u : 0u);
                const std::uint32_t ct = unit_count * 8u;
                const std::uint64_t offset =
                    static_cast<std::uint64_t>(c0 / 8u) * plane_bytes;
                const std::uint64_t bytes =
                    static_cast<std::uint64_t>(ct) * job.h * job.w * 2u;
                Buffer band_input =
                    DeviceAccess::view(*job.input, offset, bytes);
                Buffer band_output =
                    DeviceAccess::view(*job.output, offset, bytes);
                ActivationJob band = job;
                band.input = &band_input;
                band.output = &band_output;
                band.c = ct;
                append_activation_task(program, band);
                c0 += ct;
            }
            return;
        }
    }
    // The LUT loader task writes 16 scratch bytes; the sigmoid task
    // overwrites the whole output afterwards, so the output is a safe scratch.
    append_lut_loader(program, addresses.output, tables);
    append_activation_impl(program, job, addresses);
}

}  // namespace rknpu::arch::rk3588

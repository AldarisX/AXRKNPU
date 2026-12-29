#include "arch/rk356x/encoders.hpp"

#include "access.hpp"
#include "program_internal.hpp"
#include "registers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace rknpu::arch::rk356x {

using namespace rknpu::detail;

namespace {

using Word = std::uint64_t;

void reg(std::vector<Word>& body, std::uint64_t target, std::uint32_t offset,
         std::uint32_t value) {
    body.push_back(encode_register(target, offset, value));
}

std::uint32_t align4(std::uint32_t value) {
    return (value + 3u) & ~3u;
}

std::uint16_t f32_to_f16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const std::uint32_t exponent = (bits >> 23) & 0xffu;
    std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu) {
        if (mantissa == 0) return static_cast<std::uint16_t>(sign | 0x7c00u);
        std::uint16_t payload = static_cast<std::uint16_t>(mantissa >> 13);
        if (payload == 0) payload = 1;
        return static_cast<std::uint16_t>(sign | 0x7c00u | payload);
    }
    const int new_exponent = static_cast<int>(exponent) - 127 + 15;
    if (new_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (new_exponent <= 0) {
        if (new_exponent < -10) return static_cast<std::uint16_t>(sign);
        mantissa |= 0x800000u;
        const int shift = 14 - new_exponent;
        std::uint32_t half_mantissa = mantissa >> shift;
        const std::uint32_t remainder = mantissa & ((1u << shift) - 1u);
        const std::uint32_t halfway = 1u << (shift - 1);
        if (remainder > halfway ||
            (remainder == halfway && (half_mantissa & 1u) != 0)) {
            ++half_mantissa;
        }
        return static_cast<std::uint16_t>(sign | half_mantissa);
    }
    std::uint32_t half_mantissa = mantissa >> 13;
    const std::uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u ||
        (remainder == 0x1000u && (half_mantissa & 1u) != 0)) {
        ++half_mantissa;
        if (half_mantissa == 0x400u) {
            half_mantissa = 0;
            if (new_exponent + 1 >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7c00u);
            }
            return static_cast<std::uint16_t>(
                sign | (static_cast<std::uint32_t>(new_exponent + 1) << 10));
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(new_exponent) << 10) | half_mantissa);
}

std::uint64_t feature_bytes(std::uint32_t c, std::uint32_t h,
                            std::uint32_t w) {
    return static_cast<std::uint64_t>(c / 4u) *
           align4(static_cast<std::uint32_t>(static_cast<std::uint64_t>(h) * w)) *
           4u * 2u;
}

Buffer alloc_feature(Program& program, std::uint32_t c, std::uint32_t h,
                     std::uint32_t w) {
    const std::uint64_t bytes = feature_bytes(c, h, w);
    if (bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported, "softmax intermediate tensor is too large");
    }
    Buffer buffer = DeviceAccess::allocate(
        ProgramAccess::state(program).device, static_cast<std::size_t>(bytes), 0);
    ProgramAccess::retain(program, buffer);
    return buffer;
}

Buffer alloc_raw(Program& program, std::uint64_t bytes) {
    if (bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported, "softmax buffer is too large");
    }
    Buffer buffer = DeviceAccess::allocate(
        ProgramAccess::state(program).device, static_cast<std::size_t>(bytes), 0);
    ProgramAccess::retain(program, buffer);
    return buffer;
}

void emit_same(Program& program, const Buffer& a, const Buffer& b,
               const Buffer& out, std::uint32_t c, std::uint32_t h,
               ElementwiseOp op, std::uint32_t w = 1) {
    ElementwiseJob job;
    job.input_a = &a;
    job.input_b = &b;
    job.output = &out;
    job.h = h;
    job.w = w;
    job.c = c;
    job.op = op;
    encode_elementwise(program, job);
}

void emit_broadcast(Program& program, const Buffer& a, const Buffer& channel,
                    const Buffer& out, std::uint32_t c, std::uint32_t h,
                    ElementwiseOp op, std::uint32_t w = 1) {
    ElementwiseJob job;
    job.input_a = &a;
    job.input_b = &channel;
    job.output = &out;
    job.h = h;
    job.w = w;
    job.c = c;
    job.op = op;
    job.broadcast_b = true;
    encode_elementwise(program, job);
}

// Convert an aligned [C,1,1] Feature plane (plane stride 32) into the compact
// per-channel vector layout (plane stride 8) consumed by broadcast EW.
void emit_compact_channel(Program& program, const Buffer& source,
                          const Buffer& dest, std::uint32_t c) {
    const std::uint64_t src = BufferAccess::dma_address(source);
    const std::uint64_t dst = BufferAccess::dma_address(dest);
    if (src == 0 || dst == 0 ||
        src > std::numeric_limits<std::uint32_t>::max() ||
        dst > std::numeric_limits<std::uint32_t>::max()) {
        throw Error(ErrorCode::Unsupported,
                    "softmax compact-channel buffers are outside the 32-bit window");
    }
    ProgramAccess::retain(program, source);
    ProgramAccess::retain(program, dest);
    RawTask task;
    task.op_idx = 0;
    task.enable_mask = 0x18;
    task.int_mask = 0x300;
    task.op_enable = 0x18;
    auto& body = task.body;
    body.reserve(69);
    auto z = [&body](std::uint64_t target, std::uint32_t offset) {
        reg(body, target, offset, 0);
    };
    const std::uint32_t channel_field = c - 1u;
    reg(body, kTargetDpu, 0x4004, 0x0000000e);
    reg(body, kTargetDpuRdma, 0x5004, 0x0000000e);
    reg(body, kTargetDpu, 0x400c, 0x00000109);
    reg(body, kTargetDpu, 0x4010, 0x48000002);
    z(kTargetDpu, 0x4014);
    reg(body, kTargetDpu, 0x4020, static_cast<std::uint32_t>(dst));
    reg(body, kTargetDpu, 0x4024, 8);
    reg(body, kTargetDpu, 0x4030, 0);
    reg(body, kTargetDpu, 0x4034, 0);
    z(kTargetDpu, 0x4038);
    reg(body, kTargetDpu, 0x403c, (channel_field << 16) | channel_field);
    reg(body, kTargetDpu, 0x4040, 0x00000053);
    z(kTargetDpu, 0x4044);
    z(kTargetDpu, 0x4048);
    z(kTargetDpu, 0x404c);
    reg(body, kTargetDpu, 0x4050, 2);
    z(kTargetDpu, 0x4054);
    reg(body, kTargetDpu, 0x4060, 0x00000053);
    z(kTargetDpu, 0x4064);
    z(kTargetDpu, 0x4068);
    z(kTargetDpu, 0x406c);
    reg(body, kTargetDpu, 0x4070, 0x00000383);
    z(kTargetDpu, 0x4074);
    reg(body, kTargetDpu, 0x4078, 1);
    z(kTargetDpu, 0x407c);
    z(kTargetDpu, 0x4080);
    reg(body, kTargetDpu, 0x4084, 1);
    z(kTargetDpu, 0x4088);
    for (std::uint32_t offset = 0x4090; offset <= 0x40ac; offset += 4) {
        z(kTargetDpu, offset);
    }
    reg(body, kTargetDpu, 0x40c0, 8);
    z(kTargetDpu, 0x40c4);
    for (std::uint32_t offset = 0x4100; offset <= 0x412c; offset += 4) {
        z(kTargetDpu, offset);
    }
    reg(body, kTargetDpuRdma, 0x500c, 0);
    reg(body, kTargetDpuRdma, 0x5010, 0);
    reg(body, kTargetDpuRdma, 0x5014, channel_field);
    reg(body, kTargetDpuRdma, 0x5018, static_cast<std::uint32_t>(src));
    reg(body, kTargetDpuRdma, 0x501c, 1);
    z(kTargetDpuRdma, 0x5020);
    z(kTargetDpuRdma, 0x5024);
    reg(body, kTargetDpuRdma, 0x5028, 1);
    z(kTargetDpuRdma, 0x502c);
    z(kTargetDpuRdma, 0x5030);
    reg(body, kTargetDpuRdma, 0x5034, 1);
    z(kTargetDpuRdma, 0x5038);
    z(kTargetDpuRdma, 0x503c);
    z(kTargetDpuRdma, 0x5040);
    reg(body, kTargetDpuRdma, 0x5044, 0x00014041);
    z(kTargetDpuRdma, 0x5048);
    reg(body, kTargetDpuRdma, 0x504c, 24);
    z(kTargetDpuRdma, 0x5064);
    reg(body, kTargetDpuRdma, 0x5068, 0x01010101);
    ProgramAccess::append(program, std::move(task));
}

// Split a row length into a 2D [h, w] feature with w <= 32 so reductions can
// shrink both dimensions at once (9 values per 3x3 sum/pool stage instead of 3).
std::pair<std::uint32_t, std::uint32_t> reduction_split(std::uint32_t h) {
    std::uint32_t best_w = 1;
    std::uint32_t best_max = h;
    for (std::uint32_t w = 2; w <= 32u && w <= h; ++w) {
        if (h % w != 0) continue;
        const std::uint32_t a = h / w;
        const std::uint32_t m = std::max(a, w);
        if (m < best_max || (m == best_max && w > best_w)) {
            best_max = m;
            best_w = w;
        }
    }
    return {h / best_w, best_w};
}

}  // namespace

void encode_softmax(Program& program, const SoftmaxJob& job) {
    if (job.input == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "softmax input and output buffers are required");
    }
    if (job.c == 0 || job.h == 0) {
        throw Error(ErrorCode::InvalidArgument,
                    "softmax dimensions must be non-zero");
    }
    if (job.c % 16u != 0 || job.c > 8192) {
        throw Error(ErrorCode::Unsupported,
                    "softmax requires C % 16 == 0 and C <= 8192");
    }
    if (job.h > 1022) {
        throw Error(ErrorCode::Unsupported,
                    "softmax requires H <= 1022 (depthwise row reduction limit)");
    }
    const std::uint64_t required = feature_bytes(job.c, job.h, 1);
    if (job.input->size_bytes() < required || job.output->size_bytes() < required) {
        throw Error(ErrorCode::InvalidArgument,
                    "softmax feature buffer is smaller than C*H*4*2");
    }
    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.output);

    const std::uint32_t c = job.c;
    const std::uint32_t h = job.h;

    // All-ones depthwise 3x3 kernel whose only nonzero weights are the centre
    // column. With stride 3 and left/right padding it reduces H by 3 per
    // stage while preserving W=1 and each channel.
    // All-ones 3x3 depthwise kernel: each stage sums a 3x3 block, reducing
    // both dimensions by 3 at once.
    std::vector<float> weights(static_cast<std::size_t>(c) * 9u, 1.0f);
    const std::vector<std::uint16_t> packed_weights =
        pack_depthwise_weight_fp16(weights, c, 3);
    Buffer weight_buffer = alloc_raw(program, packed_weights.size() * 2u);
    weight_buffer.write(packed_weights.data(), packed_weights.size() * 2u);

    // Compact scale/2 vector: halving keeps shifted scores inside the Exp
    // LUT domain and the later square restores the exponent. Folding an
    // optional softmax scale into this factor computes softmax(scale*x)
    // without a separate full-tensor scale pass.
    Buffer half_vector = alloc_raw(program, static_cast<std::uint64_t>(c) * 2u);
    {
        const std::uint16_t half_scale = f32_to_f16(job.scale * 0.5f);
        std::vector<std::uint16_t> half(c, half_scale);
        half_vector.write(half.data(), half.size() * 2u);
    }

    // Reduce the row to a 2D feature [h', w'] (w' <= 32) and shrink both
    // dimensions by 8 per MaxPool stage. This makes each PPU task work on a
    // wide cube (a [C,400,1] cube is several times slower than its [C,20,20]
    // equivalent on this PPU) and needs fewer stages.
    const auto split = reduction_split(h);
    Buffer max_current = *job.input;
    std::uint32_t mh = split.first, mw = split.second;
    while (mh > 1 || mw > 1) {
        const std::uint32_t nh = (mh + 7u) / 8u;
        const std::uint32_t nw = (mw + 7u) / 8u;
        const std::uint32_t kh = mh > 1 ? 8u : 1u;
        const std::uint32_t kw = mw > 1 ? 8u : 1u;
        Buffer next = alloc_feature(program, c, nh, nw);
        Pool2dJob pool;
        pool.input = &max_current;
        pool.output = &next;
        pool.h = mh;
        pool.w = mw;
        pool.c = c;
        pool.kernel_h = kh;
        pool.kernel_w = kw;
        pool.stride_h = kh;
        pool.stride_w = kw;
        pool.pad_top = 0;
        pool.pad_bottom = mh > 1 ? nh * 8u - mh : 0u;
        pool.pad_left = 0;
        pool.pad_right = mw > 1 ? nw * 8u - mw : 0u;
        pool.mode = PoolMode::Max;
        encode_pool2d(program, pool);
        max_current = next;
        mh = nh;
        mw = nw;
    }

    // Negate the per-channel max on the tiny [C,1,1] feature (fresh zero
    // allocation minus max), compact it, then subtract by broadcast-Add.
    // This replaces the previous full-shape max broadcast + Sub (two full
    // passes) with one broadcast pass.
    Buffer zero_small = alloc_feature(program, c, 1, 1);
    Buffer neg_max_small = alloc_feature(program, c, 1, 1);
    emit_same(program, zero_small, max_current, neg_max_small, c, 1,
              ElementwiseOp::Sub);
    Buffer compact_neg_max = alloc_raw(program, static_cast<std::uint64_t>(c) * 2u);
    emit_compact_channel(program, neg_max_small, compact_neg_max, c);

    // Elementwise and LUT tasks run much faster with a wide W than with
    // W=1: the DPU walks W-major rows, so a [C,400,1] tensor is ~4x slower
    // than the identical memory viewed as [C,1,400]. For Feature memory the
    // H/W split only changes the logical shape, so use H=1, W=H for every
    // full-tensor stage. The reductions below (which must reduce along H)
    // keep the original [C,h,1] geometry.
    const std::uint32_t eh = 1;
    const std::uint32_t ew = h;

    Buffer shifted = alloc_feature(program, c, h, 1);
    emit_broadcast(program, *job.input, compact_neg_max, shifted, c, eh,
                   ElementwiseOp::Add, ew);

    // A scale of exactly 2 multiplies by 1.0 here (scale * 0.5 in the Exp
    // pre-scale), so the full-tensor multiply can be skipped. Attention uses
    // this when Q was already scaled by scale/2.
    Buffer shifted_half = (job.scale == 2.0f) ? shifted : alloc_feature(program, c, h, 1);
    if (job.scale != 2.0f) {
        emit_broadcast(program, shifted, half_vector, shifted_half, c, eh,
                       ElementwiseOp::Mul, ew);
    }

    Buffer exp = alloc_feature(program, c, h, 1);
    ActivationJob activation;
    activation.input = &shifted_half;
    activation.output = &exp;
    activation.h = eh;
    activation.w = ew;
    activation.c = c;
    activation.op = ActivationOp::Exp2;
    encode_activation(program, activation);

    // Sum the same 2D feature with all-ones 3x3 depthwise convolutions and
    // stride 3: every stage sums a 3x3 block, reducing both dimensions by 3.
    Buffer sum_current = exp;
    std::uint32_t sh = split.first, sw = split.second;
    while (sh > 1 || sw > 1) {
        const std::uint32_t nh = (sh + 2u) / 3u;
        const std::uint32_t nw = (sw + 2u) / 3u;
        Buffer next = alloc_feature(program, c, nh, nw);
        Conv2dJob conv;
        conv.input = &sum_current;
        conv.weight = &weight_buffer;
        conv.output = &next;
        conv.h = sh;
        conv.w = sw;
        conv.cin = c;
        conv.cout = c;
        conv.kernel = 3;
        conv.stride = 3;
        conv.pad_top = 0;
        conv.pad_bottom = nh * 3u - sh;
        conv.pad_left = 0;
        conv.pad_right = nw * 3u - sw;
        conv.depthwise = true;
        conv.activation = Activation::None;
        conv.input_layout = FeatureLayout::Aligned;
        conv.compact_c3 = false;
        encode_conv2d(program, conv);
        sum_current = next;
        sh = nh;
        sw = nw;
    }

    Buffer compact_sum = alloc_raw(program, static_cast<std::uint64_t>(c) * 2u);
    emit_compact_channel(program, sum_current, compact_sum, c);

    // Divide by the per-channel sum directly through the broadcast unit instead
    // of materialising a full [C,H] sum tensor first.
    emit_broadcast(program, exp, compact_sum, *job.output, c, eh,
                   ElementwiseOp::Div, ew);
}

}  // namespace rknpu::arch::rk356x

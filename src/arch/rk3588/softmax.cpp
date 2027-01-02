// softmax.cpp - RK3588 pure-NPU row-wise FP16 Softmax for [C][H][1]
// Features.
//
// Algorithm (all device-side):
//   * row max:   chained PPU MaxPool, using a 2D H'xW' factorization of H
//                when it reduces the number of stages (H=400 as 20x20 needs
//                two 8x8 stages instead of three 1D stages);
//   * shift:     compact row max -> EW Sub(0, max) -> per-channel broadcast
//                Add of the negated max; on the fused three-core path the
//                optional scale/2 Mul follows in the same parallel group;
//   * exp:       per-channel broadcast Mul by scale/2 (skipped when the
//                rounded multiplier is exactly 1.0, as with the YOLO
//                q_scaled path), then an Exp2 LUT activation that directly
//                returns exp(scale * (x - max)) (LUT range ~6.3 in the
//                pre-scaled exponent);
//   * row sum:   depthwise 5x5 reduction; a 2D H'xW' factorization uses
//                all-ones 5x5 kernels and reaches a 2x2 output whose pixel 0
//                holds the sum (H=400 as 20x20 takes two stages), otherwise
//                the center-column 1D chain is used;
//   * divide:    compact row sum -> per-channel broadcast Div; on the fused
//                three-core path the whole head runs in one parallel group.
// The reduced tensors end in a 1x1 (max) or 2x2 (sum) Feature whose pixel 0
// holds the result; a DPU row gather packs pixel 0 into the compact [C] EW
// vector.

#include "arch/rk3588/encoders.hpp"

#include "arch/fp16.hpp"
#include "arch/rk3588/activation_tables.hpp"
#include "arch/rk3588/layout.hpp"
#include "access.hpp"
#include "program_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace rknpu::arch::rk3588 {

using namespace rknpu::detail;

namespace {

std::uint32_t align32(std::uint32_t v) { return (v + 31u) & ~31u; }

std::uint32_t align4(std::uint32_t v) { return (v + 3u) & ~3u; }

struct ReductionStage {
    std::uint32_t h_in = 0;
    std::uint32_t h_out = 0;
    std::uint32_t pad_bottom = 0;
};

// MaxPool plan. PPU supports arbitrary plane heights and widths, but a width
// strip covers at most 32 input columns.  A 2D factorization H = H'*W' with
// W' <= 32 keeps every pool task in one strip while reducing the number of
// dependent stages (H=400 as 20x20 becomes 3x3 then 1x1 in two stages).  If
// the 1D plan has no zero padding, a 2D plan that would introduce padding is
// rejected so the row maximum keeps its exact value; otherwise both plans
// reduce to max(true_max, 0), which is still a valid softmax shift.
struct MaxStage {
    std::uint32_t h_in = 0;
    std::uint32_t w_in = 0;
    std::uint32_t h_out = 0;
    std::uint32_t w_out = 0;
    std::uint32_t kernel_h = 0;
    std::uint32_t kernel_w = 0;
    std::uint32_t stride_h = 0;
    std::uint32_t stride_w = 0;
    std::uint32_t pad_bottom = 0;
    std::uint32_t pad_right = 0;
};

struct MaxPlan {
    std::vector<MaxStage> stages;
};

MaxPlan make_max_plan_1d(std::uint32_t h) {
    MaxPlan plan;
    std::uint32_t cur_h = h;
    while (cur_h > 1u) {
        const std::uint32_t pad = (8u - (cur_h % 8u)) % 8u;
        MaxStage stage;
        stage.h_in = cur_h;
        stage.w_in = 1u;
        stage.h_out = (cur_h + pad) / 8u;
        stage.w_out = 1u;
        stage.kernel_h = 8u;
        stage.kernel_w = 1u;
        stage.stride_h = 8u;
        stage.stride_w = 1u;
        stage.pad_bottom = pad;
        plan.stages.push_back(stage);
        cur_h = stage.h_out;
    }
    return plan;
}

bool max_plan_has_padding(const MaxPlan& plan) {
    for (const MaxStage& stage : plan.stages) {
        if (stage.pad_bottom != 0u || stage.pad_right != 0u) return true;
    }
    return false;
}

MaxPlan make_max_plan_2d(std::uint32_t fh, std::uint32_t fw) {
    MaxPlan plan;
    std::uint32_t cur_h = fh;
    std::uint32_t cur_w = fw;
    while (cur_h > 1u || cur_w > 1u) {
        MaxStage stage;
        stage.h_in = cur_h;
        stage.w_in = cur_w;
        stage.h_out = cur_h;
        stage.w_out = cur_w;
        stage.kernel_h = 1u;
        stage.kernel_w = 1u;
        stage.stride_h = 1u;
        stage.stride_w = 1u;
        if (cur_h > 1u) {
            stage.pad_bottom = (8u - (cur_h % 8u)) % 8u;
            stage.h_out = (cur_h + stage.pad_bottom) / 8u;
            stage.kernel_h = 8u;
            stage.stride_h = 8u;
        }
        if (cur_w > 1u) {
            stage.pad_right = (8u - (cur_w % 8u)) % 8u;
            stage.w_out = (cur_w + stage.pad_right) / 8u;
            stage.kernel_w = 8u;
            stage.stride_w = 8u;
        }
        plan.stages.push_back(stage);
        cur_h = stage.h_out;
        cur_w = stage.w_out;
        if (plan.stages.size() > 16u) break;
    }
    return plan;
}

MaxPlan choose_max_plan(std::uint32_t h) {
    MaxPlan best = make_max_plan_1d(h);
    const bool base_padding = max_plan_has_padding(best);
    const std::size_t base_stages = best.stages.size();
    auto first_dim_sum = [](const MaxPlan& plan) {
        return plan.stages.empty()
                   ? 0u
                   : plan.stages.front().h_in + plan.stages.front().w_in;
    };
    for (std::uint32_t fh = 1u; fh <= h; ++fh) {
        if (h % fh != 0u) continue;
        const std::uint32_t fw = h / fh;
        if (fw > 32u) continue;
        MaxPlan candidate = make_max_plan_2d(fh, fw);
        const bool candidate_padding = max_plan_has_padding(candidate);
        if (candidate.stages.size() >= base_stages) continue;
        if (!base_padding && candidate_padding) continue;
        if (candidate.stages.size() < best.stages.size()) {
            best = std::move(candidate);
        } else if (candidate.stages.size() == best.stages.size()) {
            const bool best_padding = max_plan_has_padding(best);
            if (!candidate_padding && best_padding) {
                best = std::move(candidate);
            } else if (candidate_padding == best_padding &&
                       first_dim_sum(candidate) < first_dim_sum(best)) {
                best = std::move(candidate);
            }
        }
    }
    return best;
}

// Sum plan: the depthwise-conv path requires 4-pixel aligned feature planes,
// so keep every intermediate height a multiple of four.  A 5-wide reduction
// halves the number of serial stages compared with 3-wide (H=400 takes 4
// stages instead of 6).  Padding rows are zero (neutral for the sum) and the
// real data eventually collapses into row 0 of a 4-row Feature.
constexpr std::uint32_t kSumKernel = 5u;
// The captured Exp LUT maps index = input * fp16(2596).  Scaling this BN
// multiplier scales the LUT input, so Softmax folds its scale/2 factor into
// the Exp2 task instead of running a full-tensor broadcast Mul.
constexpr float kExpLutIndexScale = 2596.0f;

std::vector<ReductionStage> make_stages(std::uint32_t h) {
    std::vector<ReductionStage> stages;
    std::uint32_t cur_h = h;
    std::uint32_t real_rows = h;
    while (real_rows > 1u) {
        const std::uint32_t needed = (cur_h + kSumKernel - 1u) / kSumKernel;
        const std::uint32_t out_h =
            std::max(4u, align4(needed));
        const std::uint32_t pad_bottom = out_h * kSumKernel - cur_h;
        stages.push_back(ReductionStage{cur_h, out_h, pad_bottom});
        real_rows = (real_rows + kSumKernel - 1u) / kSumKernel;
        cur_h = out_h;
    }
    return stages;
}

struct SumStage {
    std::uint32_t h_in = 0;
    std::uint32_t w_in = 0;
    std::uint32_t h_out = 0;
    std::uint32_t w_out = 0;
    std::uint32_t pad_top = 0;
    std::uint32_t pad_bottom = 0;
    std::uint32_t pad_left = 0;
    std::uint32_t pad_right = 0;
};

struct SumPlan {
    std::uint32_t init_h = 0;
    std::uint32_t init_w = 0;
    std::vector<SumStage> stages;
};

SumPlan make_sum_plan_1d(const std::vector<ReductionStage>& stages,
                         std::uint32_t h) {
    SumPlan plan;
    plan.init_h = h;
    plan.init_w = 1u;
    constexpr std::uint32_t kCenter = (kSumKernel - 1u) / 2u;
    for (const ReductionStage& s : stages) {
        SumStage st;
        st.h_in = s.h_in;
        st.w_in = 1u;
        st.h_out = s.h_out;
        st.w_out = 1u;
        st.pad_bottom = s.pad_bottom;
        st.pad_left = kCenter;
        st.pad_right = kCenter;
        plan.stages.push_back(st);
    }
    return plan;
}

bool make_sum_plan_2d(std::uint32_t fh, std::uint32_t fw, SumPlan& out) {
    if (fh < 4u || fw == 0u) return false;
    SumPlan plan;
    plan.init_h = fh;
    plan.init_w = fw;
    std::uint32_t hh = fh;
    std::uint32_t ww = fw;
    while (hh > 5u || ww > 5u) {
        SumStage s;
        s.h_in = hh;
        s.w_in = ww;
        s.pad_bottom = (5u - (hh % 5u)) % 5u;
        s.pad_right = (5u - (ww % 5u)) % 5u;
        s.h_out = (hh + s.pad_bottom) / 5u;
        s.w_out = (ww + s.pad_right) / 5u;
        if ((s.h_in * s.w_in) % 4u != 0u ||
            (s.h_out * s.w_out) % 4u != 0u || s.h_out < 4u) {
            return false;
        }
        plan.stages.push_back(s);
        hh = s.h_out;
        ww = s.w_out;
        if (plan.stages.size() > 8u) return false;
    }
    if (hh < 4u) return false;
    SumStage f;
    f.h_in = hh;
    f.w_in = ww;
    f.pad_bottom = 10u - hh;
    f.pad_right = 10u - ww;
    f.h_out = 2u;
    f.w_out = 2u;
    if ((f.h_in * f.w_in) % 4u != 0u || f.pad_bottom > 15u ||
        f.pad_right > 15u) {
        return false;
    }
    plan.stages.push_back(f);
    out = std::move(plan);
    return true;
}

bool sum_plan_feasible(const SumPlan& plan, std::uint32_t channels) {
    if (channels == 0u) return false;
    for (const SumStage& s : plan.stages) {
        if (s.h_in < 4u || s.w_in == 0u) return false;
        if ((s.h_in * s.w_in) % 4u != 0u) return false;
        if ((s.h_out * s.w_out) % 4u != 0u) return false;
        if (channels > 32u) {
            const std::uint64_t weight_bytes =
                static_cast<std::uint64_t>(channels) * kSumKernel *
                kSumKernel * 2u;
            const std::uint32_t weight_banks = std::min<std::uint32_t>(
                3u, std::max<std::uint32_t>(
                        1u, static_cast<std::uint32_t>(
                                (weight_bytes + 32767u) / 32768u)));
            const std::uint64_t row_bytes =
                static_cast<std::uint64_t>(s.w_in) * channels * 2u;
            const std::uint64_t cap_rows =
                static_cast<std::uint64_t>(12u - weight_banks) * 32768u /
                row_bytes;
            if (static_cast<std::uint64_t>(s.h_in) > cap_rows) return false;
        }
    }
    return true;
}

struct ChannelBand {
    std::uint32_t c0 = 0;
    std::uint32_t ct = 0;
};

// Split channels into at most three bands whose boundaries are multiples of
// eight, matching the C2=8 Feature storage.  Small problems stay serial.
std::vector<ChannelBand> make_channel_bands(std::uint32_t c) {
    std::vector<ChannelBand> bands;
    if (c < 96u || c % 8u != 0u) return bands;
    const std::uint32_t units = c / 8u;
    const std::uint32_t count = std::min<std::uint32_t>(3u, units);
    if (count < 2u) return bands;
    std::vector<std::uint32_t> split(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        split[i] = units / count + (i < units % count ? 1u : 0u);
    }
    // Depthwise now handles a 24-mod-32 tail by zero-padding it to a full
    // 32-channel tile with an input copy, but that copy inserts an extra
    // serial task and breaks the fused softmax's one-band-per-core task
    // chain (measured ~3x slower for C=256). Keep choosing an
    // almost-balanced partition whose unit counts avoid that residue as a
    // fast path. C=400 (17,17,16) is unchanged.
    if (count == 3u) {
        auto bad = [](std::uint32_t u) { return u % 4u == 3u; };
        if (bad(split[0]) || bad(split[1]) || bad(split[2])) {
            const std::uint32_t base = units / 3u;
            std::uint32_t best_cost = static_cast<std::uint32_t>(-1);
            std::uint32_t best[3] = {split[0], split[1], split[2]};
            const std::uint32_t lo = base > 6u ? base - 6u : 1u;
            for (std::uint32_t a = lo; a <= base + 6u; ++a) {
                for (std::uint32_t b = lo; b <= base + 6u; ++b) {
                    if (a + b + 1u > units) continue;
                    const std::uint32_t d = units - a - b;
                    if (d == 0u || bad(a) || bad(b) || bad(d)) continue;
                    const std::uint32_t hi =
                        std::max(a, std::max(b, d));
                    const std::uint32_t lv =
                        std::min(a, std::min(b, d));
                    const std::uint32_t cost = hi - lv;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best[0] = a;
                        best[1] = b;
                        best[2] = d;
                    }
                }
            }
            if (best_cost != static_cast<std::uint32_t>(-1)) {
                std::sort(best, best + 3, std::greater<std::uint32_t>());
                split.assign(best, best + 3);
            }
        }
    }
    std::uint32_t c0 = 0;
    for (std::uint32_t u : split) {
        bands.push_back(ChannelBand{c0, u * 8u});
        c0 += u * 8u;
    }
    return bands;
}


}  // namespace

void encode_softmax(Program& program, const SoftmaxJob& job) {
    if (job.input == nullptr || job.output == nullptr) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 Softmax input and output buffers are required");
    }
    const std::uint32_t c = job.c;
    const std::uint32_t h = job.h;
    if (c == 0 || h == 0 || c % 16u != 0 || c > 4096u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 Softmax requires C % 16 == 0 and C <= 4096");
    }
    if (h % 4u != 0 || h > 1022u) {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 Softmax requires H % 4 == 0 and H <= 1022");
    }
    if (!(job.scale > 0.0f)) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 Softmax scale must be positive");
    }
    const std::uint64_t feature_bytes =
        static_cast<std::uint64_t>(c) * h * 2u;
    if (job.input->size_bytes() < feature_bytes ||
        job.output->size_bytes() < feature_bytes) {
        throw Error(ErrorCode::InvalidArgument,
                    "RK3588 Softmax buffer is smaller than C*H*2");
    }
    auto state = ProgramAccess::shared_state(program);
    if (!state || !state->device) {
        throw Error(ErrorCode::InvalidState,
                    "RK3588 Softmax has no device context");
    }
    const std::shared_ptr<DeviceState> device = state->device;
    ProgramAccess::retain(program, *job.input);
    ProgramAccess::retain(program, *job.output);

    auto alloc_raw = [&](std::uint64_t bytes) {
        if (bytes == 0 || bytes > std::numeric_limits<std::uint32_t>::max()) {
            throw Error(ErrorCode::Unsupported,
                        "RK3588 Softmax buffer is too large");
        }
        Buffer buffer = DeviceAccess::allocate(device, bytes, 0);
        ProgramAccess::retain(program, buffer);
        return buffer;
    };

    const MaxPlan max_plan = choose_max_plan(h);
    const std::vector<ReductionStage> sum_stages = make_stages(h);
    const std::vector<ChannelBand> channel_bands = make_channel_bands(c);
    const bool parallel_bands = !channel_bands.empty() && h >= 16u;

    // Feature views start at a C2=8 plane boundary; compact per-channel
    // vectors use a plain FP16 offset.
    auto feature_view = [](const Buffer& buffer, std::uint32_t c0,
                           std::uint32_t ct, std::uint32_t hh) {
        const std::uint64_t offset =
            static_cast<std::uint64_t>(c0 / 8u) * hh * 16u;
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(ct) * hh * 2u;
        return DeviceAccess::view(buffer, offset, bytes);
    };
    auto feature_view_2d = [](const Buffer& buffer, std::uint32_t c0,
                              std::uint32_t ct, std::uint32_t hh,
                              std::uint32_t ww) {
        const std::uint64_t pixels =
            static_cast<std::uint64_t>(hh) * ww;
        return DeviceAccess::view(
            buffer, static_cast<std::uint64_t>(c0 / 8u) * pixels * 16u,
            static_cast<std::uint64_t>(ct) * pixels * 2u);
    };
    auto vector_view = [](const Buffer& buffer, std::uint32_t c0,
                          std::uint32_t ct) {
        return DeviceAccess::view(buffer,
                                  static_cast<std::uint64_t>(c0) * 2u,
                                  static_cast<std::uint64_t>(ct) * 2u);
    };

    // With three bands on three cores, ordering all three band tasks of
    // each stage together keeps one band's whole PPU max chain on one core.
    // The chain ends with the band's negative max, shift Add and optional
    // scale/2 Mul. When the fused row-sum plan is also available, the same
    // parallel group continues through the Exp2 loaders/activations, sum
    // stages, row gather and Div, so the whole head is one group.  Other
    // core limits keep the existing serial-max + parallel-EW path because
    // cores would not preserve the band chain.
    std::uint32_t effective_cores = 1u;
    {
        const auto device_state = ProgramAccess::state(program).device;
        if (device_state && device_state->architecture) {
            const std::uint32_t profile_cores =
                device_state->architecture->profile().cores;
            const std::uint32_t limit =
                ProgramAccess::state(program).core_limit;
            effective_cores =
                limit == 0u
                    ? profile_cores
                    : std::min(profile_cores, std::max(1u, limit));
        }
    }
    const bool fused_max =
        parallel_bands && effective_cores == 3u &&
        ProgramAccess::can_begin_parallel(program);

    // The aligned feature layout depends only on H*W, so [C][H] is
    // physically identical to [C][1][H].  Full-row elementwise and Exp LUT
    // passes therefore use H=1,W=h: the DPU gets one wide line per plane
    // instead of h one-pixel lines.  The max/sum reductions keep their own
    // PPU/convolution geometries.
    Buffer neg_max;
    Buffer shifted;
    Buffer shifted_half;
    const std::uint16_t half = arch::f32_to_f16(job.scale * 0.5f);
    const std::uint16_t exp_bn_bits =
        arch::f32_to_f16(kExpLutIndexScale * (job.scale * 0.5f));
    const std::uint16_t exp_bn_exp = exp_bn_bits & 0x7c00u;
    const bool use_lut_bn = exp_bn_exp != 0u && exp_bn_exp != 0x7c00u;
    const bool scale_half = !use_lut_bn && half != 0x3c00u;
    // Fuse the row-max shift into the Exp2 LUT's BN stage. The PPU row max
    // is FP16; the bias task multiplies it by -K in FP32 and adds a small
    // negative margin. The resulting FP32 per-channel vector feeds the Exp
    // LUT's BN NRDMA operand, so the LUT sees exp(scale*(x - max)) without a
    // full shift pass. Reading the max feature directly avoids a separate
    // negmax EW task; the still-open fused max group carries the bias, Exp,
    // sum and Div tasks without a group barrier.
    const bool fuse_exp_shift = job.fuse_exp_shift && use_lut_bn && fused_max &&
        channel_bands.size() == 3u && max_plan_has_padding(max_plan);
    const std::uint16_t bias_mul_bits =
        static_cast<std::uint16_t>(exp_bn_bits | 0x8000u);
    constexpr float kBiasMargin = -128.0f;
    std::vector<Buffer> fused_max_views;
    std::vector<Buffer> fused_bias;
    std::unique_ptr<ParallelScope> shared_scope;
    if (fused_max) {
        shared_scope = std::make_unique<ParallelScope>(program);
        Buffer max_current = *job.input;
        for (const MaxStage& stage : max_plan.stages) {
            Buffer next = alloc_raw(static_cast<std::uint64_t>(c) *
                                    stage.h_out * stage.w_out * 2u);
            for (const ChannelBand& band : channel_bands) {
                Buffer input = feature_view_2d(max_current, band.c0, band.ct,
                                               stage.h_in, stage.w_in);
                Buffer output = feature_view_2d(next, band.c0, band.ct,
                                                stage.h_out, stage.w_out);
                Pool2dJob pool;
                pool.input = &input;
                pool.output = &output;
                pool.h = stage.h_in;
                pool.w = stage.w_in;
                pool.c = band.ct;
                pool.kernel_h = stage.kernel_h;
                pool.kernel_w = stage.kernel_w;
                pool.stride_h = stage.stride_h;
                pool.stride_w = stage.stride_w;
                pool.pad_top = 0;
                pool.pad_bottom = stage.pad_bottom;
                pool.pad_left = 0;
                pool.pad_right = stage.pad_right;
                pool.mode = PoolMode::Max;
                encode_pool2d(program, pool);
            }
            max_current = next;
        }
        if (fuse_exp_shift) {
            for (const ChannelBand& band : channel_bands) {
                fused_max_views.push_back(
                    feature_view(max_current, band.c0, band.ct, 1u));
                fused_bias.push_back(alloc_raw(std::max<std::uint64_t>(
                    static_cast<std::uint64_t>(band.ct) * 4u, 4096u)));
            }
            shifted = *job.input;
        } else {
            Buffer zero_vec = alloc_raw(static_cast<std::uint64_t>(c) * 2u);
            {
                std::vector<std::uint16_t> zeros(c, 0u);
                zero_vec.write(zeros.data(), zeros.size() * 2u);
            }
            neg_max = alloc_raw(static_cast<std::uint64_t>(c) * 2u);
            for (const ChannelBand& band : channel_bands) {
                Buffer zero = vector_view(zero_vec, band.c0, band.ct);
                Buffer max = vector_view(max_current, band.c0, band.ct);
                Buffer neg = vector_view(neg_max, band.c0, band.ct);
                ElementwiseJob sub;
                sub.input_a = &zero;
                sub.input_b = &max;
                sub.output = &neg;
                sub.h = 1;
                sub.w = 1;
                sub.c = band.ct;
                sub.op = ElementwiseOp::Sub;
                encode_elementwise(program, sub);
            }
            shifted = alloc_raw(feature_bytes);
            for (const ChannelBand& band : channel_bands) {
                Buffer input =
                    feature_view(*job.input, band.c0, band.ct, h);
                Buffer neg = vector_view(neg_max, band.c0, band.ct);
                Buffer output = feature_view(shifted, band.c0, band.ct, h);
                ElementwiseJob add;
                add.input_a = &input;
                add.input_b = &neg;
                add.output = &output;
                add.h = 1u;
                add.w = h;
                add.c = band.ct;
                add.op = ElementwiseOp::Add;
                add.broadcast_b = true;
                encode_elementwise(program, add);
            }
        }
        if (scale_half) {
            Buffer half_vec = alloc_raw(static_cast<std::uint64_t>(c) * 2u);
            std::vector<std::uint16_t> values(c, half);
            half_vec.write(values.data(), values.size() * 2u);
            shifted_half = alloc_raw(feature_bytes);
            for (const ChannelBand& band : channel_bands) {
                Buffer input = feature_view(shifted, band.c0, band.ct, h);
                Buffer scale = vector_view(half_vec, band.c0, band.ct);
                Buffer output =
                    feature_view(shifted_half, band.c0, band.ct, h);
                ElementwiseJob mul;
                mul.input_a = &input;
                mul.input_b = &scale;
                mul.output = &output;
                mul.h = 1u;
                mul.w = h;
                mul.c = band.ct;
                mul.op = ElementwiseOp::Mul;
                mul.broadcast_b = true;
                encode_elementwise(program, mul);
            }
        } else {
            shifted_half = shifted;
        }
    } else {
        Buffer max_current = *job.input;
        for (const MaxStage& stage : max_plan.stages) {
            Buffer next = alloc_raw(static_cast<std::uint64_t>(c) *
                                    stage.h_out * stage.w_out * 2u);
            Pool2dJob pool;
            pool.input = &max_current;
            pool.output = &next;
            pool.h = stage.h_in;
            pool.w = stage.w_in;
            pool.c = c;
            pool.kernel_h = stage.kernel_h;
            pool.kernel_w = stage.kernel_w;
            pool.stride_h = stage.stride_h;
            pool.stride_w = stage.stride_w;
            pool.pad_top = 0;
            pool.pad_bottom = stage.pad_bottom;
            pool.pad_left = 0;
            pool.pad_right = stage.pad_right;
            pool.mode = PoolMode::Max;
            encode_pool2d(program, pool);
            max_current = next;
        }
        Buffer zero_vec = alloc_raw(static_cast<std::uint64_t>(c) * 2u);
        {
            std::vector<std::uint16_t> zeros(c, 0u);
            zero_vec.write(zeros.data(), zeros.size() * 2u);
        }
        neg_max = alloc_raw(static_cast<std::uint64_t>(c) * 2u);
        {
            ElementwiseJob sub;
            sub.input_a = &zero_vec;
            sub.input_b = &max_current;
            sub.output = &neg_max;
            sub.h = 1;
            sub.w = 1;
            sub.c = c;
            sub.op = ElementwiseOp::Sub;
            encode_elementwise(program, sub);
        }

        // ---- shift, scale/2, exp, square ---------------------------------
        shifted = alloc_raw(feature_bytes);
        if (parallel_bands) {
            ParallelScope parallel(program);
            for (const ChannelBand& band : channel_bands) {
                Buffer input =
                    feature_view(*job.input, band.c0, band.ct, h);
                Buffer neg = vector_view(neg_max, band.c0, band.ct);
                Buffer output = feature_view(shifted, band.c0, band.ct, h);
                ElementwiseJob add;
                add.input_a = &input;
                add.input_b = &neg;
                add.output = &output;
                add.h = 1u;
                add.w = h;
                add.c = band.ct;
                add.op = ElementwiseOp::Add;
                add.broadcast_b = true;
                encode_elementwise(program, add);
            }
        } else {
            ElementwiseJob add;
            add.input_a = job.input;
            add.input_b = &neg_max;
            add.output = &shifted;
            add.h = 1u;
            add.w = h;
            add.c = c;
            add.op = ElementwiseOp::Add;
            add.broadcast_b = true;
            encode_elementwise(program, add);
        }
    }

    if (!fused_max) {
        shifted_half = shifted;
        if (scale_half) {
            Buffer half_vec = alloc_raw(static_cast<std::uint64_t>(c) * 2u);
            std::vector<std::uint16_t> values(c, half);
            half_vec.write(values.data(), values.size() * 2u);
            shifted_half = alloc_raw(feature_bytes);
            if (parallel_bands) {
                ParallelScope parallel(program);
                for (const ChannelBand& band : channel_bands) {
                    Buffer input =
                        feature_view(shifted, band.c0, band.ct, h);
                    Buffer scale = vector_view(half_vec, band.c0, band.ct);
                    Buffer output =
                        feature_view(shifted_half, band.c0, band.ct, h);
                    ElementwiseJob mul;
                    mul.input_a = &input;
                    mul.input_b = &scale;
                    mul.output = &output;
                    mul.h = 1u;
                    mul.w = h;
                    mul.c = band.ct;
                    mul.op = ElementwiseOp::Mul;
                    mul.broadcast_b = true;
                    encode_elementwise(program, mul);
                }
            } else {
                ElementwiseJob mul;
                mul.input_a = &shifted;
                mul.input_b = &half_vec;
                mul.output = &shifted_half;
                mul.h = 1u;
                mul.w = h;
                mul.c = c;
                mul.op = ElementwiseOp::Mul;
                mul.broadcast_b = true;
                encode_elementwise(program, mul);
            }
        }
    }
    // ---- row sum ----------------------------------------------------------
    constexpr std::uint32_t kKernel = kSumKernel;
    constexpr std::uint32_t kCenter = (kKernel - 1u) / 2u;

    const SumPlan sum_plan_1d = make_sum_plan_1d(sum_stages, h);
    const bool band_fusion_eligible =
        parallel_bands && effective_cores == 3u && channel_bands.size() == 3u &&
        (ProgramAccess::state(program).active_parallel_group == 0u ||
         shared_scope != nullptr);
    SumPlan fused_plan;
    bool fused_plan_two_d = false;
    bool fused_plan_available = false;
    if (band_fusion_eligible) {
        bool plan_1d_ok = true;
        for (const ChannelBand& band : channel_bands) {
            if (!sum_plan_feasible(sum_plan_1d, band.ct)) {
                plan_1d_ok = false;
                break;
            }
        }
        if (plan_1d_ok) {
            fused_plan = sum_plan_1d;
            fused_plan_available = true;
        }
        auto plan_cost = [](const SumPlan& plan) {
            std::uint64_t total = 0;
            for (const SumStage& s : plan.stages) {
                total += static_cast<std::uint64_t>(s.h_out) * s.w_out;
            }
            return total;
        };
        for (std::uint32_t fh = 4u; fh <= h; ++fh) {
            if (h % fh != 0u) continue;
            const std::uint32_t fw = h / fh;
            SumPlan candidate;
            if (!make_sum_plan_2d(fh, fw, candidate)) continue;
            bool ok = true;
            for (const ChannelBand& band : channel_bands) {
                if (!sum_plan_feasible(candidate, band.ct)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            if (!fused_plan_available ||
                candidate.stages.size() < fused_plan.stages.size() ||
                (fused_plan_two_d &&
                 candidate.stages.size() == fused_plan.stages.size() &&
                 plan_cost(candidate) < plan_cost(fused_plan))) {
                fused_plan = std::move(candidate);
                fused_plan_available = true;
                fused_plan_two_d = true;
            }
        }
    }
    // With the negmax task removed, the PPU max tasks are still the last
    // tasks before this point. The fused max scope is already open, so its
    // reset-flagged PPU tasks are followed by the bias/Exp/sum/Div tasks in
    // the same group and never become the slice tail; keeping that scope open
    // is safe and avoids a group barrier.
    const bool fused_sum = fused_plan_available &&
        (shared_scope != nullptr ||
         ProgramAccess::can_begin_parallel(program));
    const bool two_d_sum = fused_sum && fused_plan_two_d;
    if (shared_scope && !fused_sum) {
        shared_scope.reset();
    }
    if (!shared_scope && fused_sum) {
        shared_scope = std::make_unique<ParallelScope>(program);
    }

    std::vector<float> weights(
        static_cast<std::size_t>(c) * kKernel * kKernel, 0.0f);
    for (std::uint32_t ch = 0; ch < c; ++ch) {
        if (two_d_sum) {
            for (std::uint32_t ky = 0; ky < kKernel; ++ky) {
                for (std::uint32_t kx = 0; kx < kKernel; ++kx) {
                    weights[(static_cast<std::size_t>(ch) * kKernel + ky) *
                                kKernel +
                            kx] = 1.0f;
                }
            }
        } else {
            for (std::uint32_t ky = 0; ky < kKernel; ++ky) {
                weights[(static_cast<std::size_t>(ch) * kKernel + ky) *
                            kKernel +
                        kCenter] = 1.0f;
            }
        }
    }
    Buffer sum_vec = alloc_raw(static_cast<std::uint64_t>(c) * 2u);
    ProgramAccess::retain(program, sum_vec);

    // The fused max chain may already have opened shared_scope. The Exp2
    // loader/activation and the fused row-sum/divide keep using that group
    // (creating it here when the max chain was serial), so each core runs its
    // band's max chain, shift, Mul, loader, activation, sum stages, gather and
    // Div in order without any intermediate group barrier.
    Buffer exp_buf = alloc_raw(feature_bytes);
    if (parallel_bands) {
        std::vector<Buffer> inputs;
        std::vector<Buffer> outputs;
        inputs.reserve(channel_bands.size());
        outputs.reserve(channel_bands.size());
        for (const ChannelBand& band : channel_bands) {
            inputs.push_back(feature_view(shifted_half, band.c0, band.ct, h));
            outputs.push_back(feature_view(exp_buf, band.c0, band.ct, h));
        }
        std::unique_ptr<ParallelScope> exp_scope;
        if (!shared_scope) {
            exp_scope = std::make_unique<ParallelScope>(program);
        }
        if (fuse_exp_shift) {
            for (std::size_t i = 0; i < channel_bands.size(); ++i) {
                append_bn_bias_task(program, fused_max_views[i], fused_bias[i],
                                    channel_bands[i].ct, bias_mul_bits,
                                    kBiasMargin);
            }
        }
        // The fused path writes the FP32 shift before each band's Exp task
        // and loads the Exp2 table inline in that activation task. The generic
        // path keeps separate loaders so every core loads the table before the
        // activation tasks.
        if (!fuse_exp_shift) {
            for (const Buffer& output : outputs) {
                append_lut_loader(program, BufferAccess::dma_address(output),
                                  exp2_lut::kStorage.values, true);
            }
        }
        for (std::size_t i = 0; i < channel_bands.size(); ++i) {
            ActivationJob activation;
            activation.input = &inputs[i];
            activation.output = &outputs[i];
            activation.h = 1u;
            activation.w = h;
            activation.c = channel_bands[i].ct;
            activation.op = ActivationOp::Exp;
            activation.lut_bn_mul = use_lut_bn ? exp_bn_bits : 0u;
            if (fuse_exp_shift) {
                activation.bn_bias = &fused_bias[i];
                activation.lut_table = exp2_lut::kStorage.values;
                activation.lut_le_only = true;
            }
            append_activation_task(program, activation);
        }
    } else {
        ProgramAccess::state(program).job_flags = 1u;
        append_lut_loader(program, BufferAccess::dma_address(exp_buf),
                          exp2_lut::kStorage.values, true);
        ActivationJob activation;
        activation.input = &shifted_half;
        activation.output = &exp_buf;
        activation.h = 1u;
        activation.w = h;
        activation.c = c;
        activation.op = ActivationOp::Exp;
        activation.lut_bn_mul = use_lut_bn ? exp_bn_bits : 0u;
        append_activation_task(program, activation);
    }

    std::uint32_t sum_h = 0;

    if (fused_sum) {
        std::vector<Buffer> band_weights;
        band_weights.reserve(channel_bands.size());
        for (const ChannelBand& band : channel_bands) {
            std::vector<float> band_w(
                static_cast<std::size_t>(band.ct) * kKernel * kKernel, 0.0f);
            for (std::uint32_t ch = 0; ch < band.ct; ++ch) {
                const std::size_t src =
                    static_cast<std::size_t>(band.c0 + ch) * kKernel * kKernel;
                const std::size_t dst =
                    static_cast<std::size_t>(ch) * kKernel * kKernel;
                for (std::uint32_t t = 0; t < kKernel * kKernel; ++t) {
                    band_w[dst + t] = weights[src + t];
                }
            }
            const std::vector<std::uint16_t> packed =
                pack_depthwise_weight_fp16(band_w, band.ct, kKernel);
            Buffer wb =
                alloc_raw(static_cast<std::uint64_t>(packed.size()) * 2u);
            wb.write(packed.data(), packed.size() * 2u);
            band_weights.push_back(wb);
        }
        std::vector<Buffer> band_current;
        band_current.reserve(channel_bands.size());
        for (const ChannelBand& band : channel_bands) {
            band_current.push_back(feature_view_2d(
                exp_buf, band.c0, band.ct, fused_plan.init_h,
                fused_plan.init_w));
        }
        std::unique_ptr<ParallelScope> sum_scope;
        if (!shared_scope) {
            sum_scope = std::make_unique<ParallelScope>(program);
        }
        for (const SumStage& stage : fused_plan.stages) {
            for (std::size_t i = 0; i < channel_bands.size(); ++i) {
                const ChannelBand& band = channel_bands[i];
                Buffer next = alloc_raw(
                    static_cast<std::uint64_t>(align32(band.ct)) *
                    stage.h_out * stage.w_out * 2u);
                Conv2dJob conv;
                conv.input = &band_current[i];
                conv.weight = &band_weights[i];
                conv.output = &next;
                conv.h = stage.h_in;
                conv.w = stage.w_in;
                conv.cin = band.ct;
                conv.cout = band.ct;
                conv.kernel = kKernel;
                conv.stride = kKernel;
                conv.pad_top = stage.pad_top;
                conv.pad_bottom = stage.pad_bottom;
                conv.pad_left = stage.pad_left;
                conv.pad_right = stage.pad_right;
                conv.depthwise = true;
                conv.activation = Activation::None;
                conv.input_layout = FeatureLayout::Aligned;
                conv.compact_c3 = false;
                encode_conv2d(program, conv);
                band_current[i] = next;
            }
        }
        const std::uint32_t sum_pixels =
            fused_plan.stages.back().h_out * fused_plan.stages.back().w_out;
        for (std::size_t i = 0; i < channel_bands.size(); ++i) {
            const ChannelBand& band = channel_bands[i];
            append_feature_row_to_normal(
                program, BufferAccess::dma_address(band_current[i]),
                sum_pixels, band.ct, 0,
                BufferAccess::dma_address(sum_vec) +
                    static_cast<std::uint64_t>(band.c0) * 2u);
        }
        // Each band's Div depends only on its own row gather. Appending the
        // Div tasks to the same parallel group lets every core run the full
        // band chain (sum stages, gather, Div) without a group barrier
        // between the row sum and the divide.
        for (const ChannelBand& band : channel_bands) {
            Buffer input = feature_view(exp_buf, band.c0, band.ct, h);
            Buffer sum = vector_view(sum_vec, band.c0, band.ct);
            Buffer output = feature_view(*job.output, band.c0, band.ct, h);
            ElementwiseJob div;
            div.input_a = &input;
            div.input_b = &sum;
            div.output = &output;
            div.h = 1u;
            div.w = h;
            div.c = band.ct;
            div.op = ElementwiseOp::Div;
            div.broadcast_b = true;
            encode_elementwise(program, div);
        }
    } else {
        const std::vector<std::uint16_t> packed_weights =
            pack_depthwise_weight_fp16(weights, c, kKernel);
        Buffer weight_buf =
            alloc_raw(static_cast<std::uint64_t>(packed_weights.size()) * 2u);
        weight_buf.write(packed_weights.data(), packed_weights.size() * 2u);
        Buffer sum_current = exp_buf;
        const std::uint32_t storage_c = align32(c);
        for (const ReductionStage& stage : sum_stages) {
            Buffer next = alloc_raw(
                static_cast<std::uint64_t>(storage_c) * stage.h_out * 2u);
            Conv2dJob conv;
            conv.input = &sum_current;
            conv.weight = &weight_buf;
            conv.output = &next;
            conv.h = stage.h_in;
            conv.w = 1;
            conv.cin = c;
            conv.cout = c;
            conv.kernel = kKernel;
            conv.stride = kKernel;
            conv.pad_top = 0;
            conv.pad_bottom = stage.pad_bottom;
            conv.pad_left = kCenter;
            conv.pad_right = kCenter;
            conv.depthwise = true;
            conv.activation = Activation::None;
            conv.input_layout = FeatureLayout::Aligned;
            conv.compact_c3 = false;
            encode_conv2d(program, conv);
            sum_current = next;
            sum_h = stage.h_out;
        }
        append_feature_row_to_normal(
            program, BufferAccess::dma_address(sum_current), sum_h, c, 0,
            BufferAccess::dma_address(sum_vec));
    }

    // ---- divide -----------------------------------------------------------
    if (!fused_sum) {
        if (parallel_bands) {
            ParallelScope parallel(program);
            for (const ChannelBand& band : channel_bands) {
                Buffer input = feature_view(exp_buf, band.c0, band.ct, h);
                Buffer sum = vector_view(sum_vec, band.c0, band.ct);
                Buffer output = feature_view(*job.output, band.c0, band.ct, h);
                ElementwiseJob div;
                div.input_a = &input;
                div.input_b = &sum;
                div.output = &output;
                div.h = 1u;
                div.w = h;
                div.c = band.ct;
                div.op = ElementwiseOp::Div;
                div.broadcast_b = true;
                encode_elementwise(program, div);
            }
        } else {
            ElementwiseJob div;
            div.input_a = &exp_buf;
            div.input_b = &sum_vec;
            div.output = job.output;
            div.h = 1u;
            div.w = h;
            div.c = c;
            div.op = ElementwiseOp::Div;
            div.broadcast_b = true;
            encode_elementwise(program, div);
        }
    }
}

}  // namespace rknpu::arch::rk3588

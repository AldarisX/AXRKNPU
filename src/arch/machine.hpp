// machine.hpp - SoC profiles and architecture-specific operator encoding
#pragma once

#include "rknpu/capability.hpp"
#include "rknpu/error.hpp"
#include "rknpu/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace rknpu {

class Buffer;
class Program;

namespace arch {

enum class Activation {
    None,
    SiLU,
};

// One dense or depthwise convolution. The architecture backend validates the
// combination of geometry, dtype and buffer layouts against its own hardware
// constraints before emitting tasks.
struct Conv2dJob {
    const Buffer* input = nullptr;
    const Buffer* weight = nullptr;
    const Buffer* output = nullptr;
    const Buffer* bias = nullptr;  // one FP32 value per output channel, or null
    const Buffer* residual = nullptr;  // optional same-shape FP16 Feature addend
    uint32_t h = 0;
    uint32_t w = 0;
    uint32_t cin = 0;
    uint32_t cout = 0;
    uint32_t kernel = 0;
    uint32_t stride = 0;
    uint32_t pad_top = 0;
    uint32_t pad_bottom = 0;
    uint32_t pad_left = 0;
    uint32_t pad_right = 0;
    bool depthwise = false;
    Activation activation = Activation::None;
    bool silu_scaled = false;  // weights/bias pre-scaled by 1/F; SiLU output scaled by 1/restore
    bool silu_scaled_keep = false;  // leave the scaled FP16 intermediate in the output
    bool silu_direct_offset = false;  // host API: write FP16 SiLU(x)+offset directly
    // Use the wide-range direct LUT (Q8, outputs up to ~256) instead of the
    // default Q10 table (outputs up to ~64). Requires silu_direct_offset.
    bool silu_direct_wide = false;
    // Use the mid-range direct LUT (Q9, outputs up to ~128) instead of the
    // default Q10 table. Requires silu_direct_offset; mutually exclusive with
    // silu_direct_wide.
    bool silu_direct_mid = false;
    // Use the Q6 direct LUT (outputs up to ~1024). Requires
    // silu_direct_offset; mutually exclusive with mid/wide.
    bool silu_direct_q6 = false;
    float input_offset = 0.0f;  // constant offset carried by every input channel
    FeatureLayout input_layout = FeatureLayout::Compact;
    // First-layer compact C=3 path: input is NHWC FP16 with rows stored as
    // ceil(3W/4) groups of four elements; weight is [N/8][tap][8][4] FP16
    // (C padded with zero).
    bool compact_c3 = false;
};

// Raw INT8 convolution: signed INT8 feature input [C2=16] times signed
// INT8 weights into a raw INT32 accumulator feature [C2=4]. The caller owns
// the packed buffers; Device exposes the host pack/unpack helpers and storage
// sizes for the active architecture. No bias, activation or dequantization is
// applied by this primitive.
struct Int8Conv2dJob {
    const Buffer* input = nullptr;
    const Buffer* weight = nullptr;
    const Buffer* output = nullptr;
    uint32_t h = 0;
    uint32_t w = 0;
    uint32_t cin = 0;
    uint32_t cout = 0;
    uint32_t kernel = 0;
    uint32_t stride = 1;
    uint32_t pad_top = 0;
    uint32_t pad_bottom = 0;
    uint32_t pad_left = 0;
    uint32_t pad_right = 0;
};

// SoC-specific input-channel tiling decision for a dense convolution.
struct Conv2dChannelPlan {
    bool required = false;
    // Input-channel counts of each chunk (in order).  Empty when required is
    // false; empty with required=true means the shape needs tiling but the
    // backend cannot produce a valid chunk partition.
    std::vector<std::uint32_t> chunks;
};

struct MatMulJob {
    const Buffer* input = nullptr;
    const Buffer* weight = nullptr;
    const Buffer* output = nullptr;
    uint32_t m = 0;
    uint32_t k = 0;
    uint32_t n = 0;
    // Byte offset of the A matrix inside its input buffer (0 for feature
    // tensors, a 32-byte block offset for the feature-transpose path).
    std::uint64_t a_offset = 0;
    // CBUF data banks assigned to A (1..7). More banks allow a larger A tile
    // per CNA task; 0 keeps the historical 1-bank (32 KiB) configuration.
    std::uint32_t data_banks = 0;
    // false: A is normal row-major [M,K] FP16; true: A is the backend's
    // native feature layout for [C=K,H=M,W=1] (RK356x [K/4][M][4], RK3588
    // [K/8][M][8]).
    bool a_native = false;
    // Native-A storage stride in pixels per channel group. 0 means the
    // compact development layout stride M; public Feature tensors derive it
    // from the architecture's storage size (RK356x align4(M), RK3588 M).
    uint32_t a_storage_stride = 0;
    // The result is always an FP16 Feature [C=N,H=M,W=1] holding (A*B)^T;
    // the physical layout is owned by the backend.
};

// Device-side layout conversion for MatMul B. The source is a contiguous FP16
// [N,K] matrix (i.e. B^T in normal layout); the destination is the backend's
// native B layout (RK356x [N/8][K/16][8][16]).
struct MatMulBPackJob {
    const Buffer* transposed = nullptr;
    const Buffer* native_b = nullptr;
    uint32_t k = 0;
    uint32_t n = 0;
    // The caller guarantees native_b padding is already zero (for example a
    // freshly allocated internal transpose buffer).  This allows the pack to
    // skip zero-fill tasks and parallelize the data copies.
    bool destination_zero_filled = false;
};

// Device-side transpose between the feature [C/4][H][W][4] layout and a
// contiguous normal FP16 [T][C] matrix (T = H*W); normal[t,c] = feature[c,h,w]
// with t = h*W+w. FeatureToNormal writes one DPU task per token; NormalToFeature
// writes one DPU task per 4-channel feature group.
enum class LayoutTransformDirection { FeatureToNormal, NormalToFeature };

struct LayoutTransformJob {
    const Buffer* feature = nullptr;
    const Buffer* normal = nullptr;
    uint32_t c = 0;
    uint32_t t = 0;
    // FeatureToNormal only: optional normal-row stride in elements. Zero
    // keeps the default row-major [t][c] layout; a larger stride leaves the
    // tail of each row untouched so the caller can zero-pad the K dimension.
    uint32_t normal_row_stride = 0;
    LayoutTransformDirection direction = LayoutTransformDirection::FeatureToNormal;
};

// Logical transpose of a Feature tensor: input [C][H][W] (T=H*W) ->
// output [T][C][1], output[t][c] = input[c][h][w] for t=h*W+w.
struct FeatureTransposeJob {
    const Buffer* input = nullptr;
    const Buffer* output = nullptr;
    uint32_t c = 0;
    uint32_t t = 0;
};

// Transpose several Feature [C][T] tensors and place the results in
// consecutive blocks of one Feature [count*stride][C][1].  Input h occupies
// output channels [h*stride, h*stride+T); channels T..stride-1 of each block
// are padding.  stride defaults to T (no padding).
struct FeatureTransposeConcatJob {
    const Buffer* const* inputs = nullptr;
    uint32_t count = 0;
    const Buffer* output = nullptr;
    uint32_t c = 0;
    uint32_t t = 0;
    uint32_t stride = 0;
};

enum class PoolMode {
    Max,
};

struct Pool2dJob {
    const Buffer* input = nullptr;
    const Buffer* output = nullptr;
    uint32_t h = 0;
    uint32_t w = 0;
    uint32_t c = 0;
    uint32_t kernel_h = 0;
    uint32_t kernel_w = 0;
    uint32_t stride_h = 0;
    uint32_t stride_w = 0;
    uint32_t pad_top = 0;
    uint32_t pad_bottom = 0;
    uint32_t pad_left = 0;
    uint32_t pad_right = 0;
    PoolMode mode = PoolMode::Max;
};

enum class UpsampleMode {
    Nearest,
};

struct UpsampleJob {
    const Buffer* input = nullptr;
    const Buffer* output = nullptr;
    uint32_t h = 0;
    uint32_t w = 0;
    uint32_t c = 0;
    uint32_t scale_h = 2;
    uint32_t scale_w = 2;
    UpsampleMode mode = UpsampleMode::Nearest;
};

struct ConcatJob {
    std::vector<const Buffer*> inputs;
    std::vector<uint32_t> input_channels;
    const Buffer* output = nullptr;
    uint32_t output_channels = 0;
    uint32_t h = 0;
    uint32_t w = 0;
    FeatureLayout input_layout = FeatureLayout::Compact;
};

struct SplitJob {
    const Buffer* input = nullptr;
    uint32_t input_channels = 0;
    std::vector<const Buffer*> outputs;
    std::vector<uint32_t> output_channels;
    uint32_t h = 0;
    uint32_t w = 0;
    FeatureLayout input_layout = FeatureLayout::Compact;
};

enum class ElementwiseOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
};

struct ElementwiseJob {
    const Buffer* input_a = nullptr;
    const Buffer* input_b = nullptr;
    const Buffer* output = nullptr;
    uint32_t h = 0;
    uint32_t w = 0;
    uint32_t c = 0;
    ElementwiseOp op = ElementwiseOp::Add;
    // When true, input_b is a per-channel Feature tensor [C,1,1] and is
    // broadcast over the H*W pixels of input_a.
    bool broadcast_b = false;
    // Optional stride in bytes between successive 8-channel C2 planes.  Zero
    // keeps the default contiguous width*16 layout.  A non-zero value lets a
    // caller process a spatial band inside a larger feature: the buffers are
    // viewed at the band row offset and the stride is the full-plane size.
    uint32_t plane_stride_bytes = 0;
};

struct SoftmaxJob {
    const Buffer* input = nullptr;
    const Buffer* output = nullptr;
    uint32_t c = 0;
    uint32_t h = 0;
    // Positive input scale folded into the Exp stage: computes
    // softmax(scale * input) along H without materialising a scaled tensor.
    float scale = 1.0f;
    // Optional fast path: fuse the row-max shift into the Exp LUT's BN stage
    // via a device-generated FP32 per-channel bias. The generic softmax
    // leaves this false and uses the separate shift pass.
    bool fuse_exp_shift = false;
};

enum class ActivationOp {
    Sigmoid,
    Exp,
    Exp2,
};

struct ActivationJob {
    const Buffer* input = nullptr;
    const Buffer* output = nullptr;
    uint32_t h = 0;
    uint32_t w = 0;
    uint32_t c = 0;
    ActivationOp op = ActivationOp::Sigmoid;
    // Optional LUT index multiplier (FP16 bits) replacing the default
    // fp16(2596) mapping; 0 keeps the default.  RK3588 uses it to fold a
    // scalar input scale into the Exp2 LUT instead of a broadcast Mul.
    uint16_t lut_bn_mul = 0;
    // Optional compact FP32 per-channel BN ALU operand, added in the LUT
    // index domain before the LUT. RK3588 reads this operand through NRDMA.
    const Buffer* bn_bias = nullptr;
    // Optional inline LUT table load before the activation's DPU wake word.
    const std::uint32_t (*lut_table)[513] = nullptr;
    bool lut_le_only = false;
};

struct MachineProfile {
    Soc soc = Soc::Unknown;
    const char* name = "unknown";
    uint32_t cores = 0;
    uint32_t cbuf_banks = 0;
    uint32_t cbuf_bank_bytes = 0;
    uint32_t default_core_mask = 1;
    // Driver BO allocation properties used by the RKNPU runtime on this SoC.
    // RK3566 vendor captures use 0x403 with core_mask=1; buffers allocated
    // without these flags reject the cache-sync ioctl used below.
    uint32_t mem_alloc_flags = 0x403;
    uint32_t mem_core_mask = 1;
    // Some vendor drivers (RK3588) require the submit's task range to be
    // routed explicitly through subcore_task[] even for a single-core job.
    // Zero keeps the legacy implicit range used by RK3566. RK3588 fills all
    // five slots: one/two cores read slots 0..1, three cores read slots 2..4.
    uint32_t subcore_task_slots = 0;
};

// Command-chain parameters that vary by NPU generation. Register/operator
// fields live in the per-SoC encoders; this only describes how tasks are
// linked and how the PC block counts the fetched words.
struct PcChainSpec {
    uint64_t target_nop = 0x0001;
    uint64_t target_version = 0x0041;
    uint64_t target_pc = 0x0081;
    uint64_t target_pc_reg = 0x0101;
    uint32_t reg_operation_enable = 0x0008;
    uint32_t reg_pc_base_address = 0x0010;
    uint32_t reg_pc_register_amounts = 0x0014;
    uint32_t amount_scale = 1;
    uint32_t chunk_alignment = 128;
};

// A backend implements hardware-specific lowering. Generic Program/Device
// code and the public API stay independent of a particular SoC.
class Architecture {
public:
    virtual ~Architecture() = default;

    virtual const MachineProfile& profile() const noexcept = 0;
    virtual const PcChainSpec& pc_chain() const noexcept = 0;

    virtual void encode_conv2d(Program& program, const Conv2dJob& job) = 0;
    virtual void encode_matmul(Program& program, const MatMulJob& job) = 0;
    virtual void encode_pool2d(Program& program, const Pool2dJob& job) = 0;
    virtual void encode_upsample(Program& program, const UpsampleJob& job) = 0;
    virtual void encode_concat(Program& program, const ConcatJob& job) = 0;
    virtual void encode_split(Program& program, const SplitJob& job) = 0;
    virtual void encode_elementwise(Program& program, const ElementwiseJob& job) = 0;
    virtual void encode_activation(Program& program, const ActivationJob& job) = 0;
    virtual void encode_softmax(Program& program, const SoftmaxJob& job) = 0;
    virtual void encode_matmul_b_pack(Program& program,
                                      const MatMulBPackJob& job) = 0;
    virtual void encode_layout_transform(Program& program,
                                         const LayoutTransformJob& job) = 0;
    virtual void encode_feature_transpose(Program& program,
                                          const FeatureTransposeJob& job) = 0;
    // Optional optimized concatenated transpose.  Returns false when the
    // backend has no optimized path; the public API then falls back to one
    // encode_feature_transpose per input into output channel slices.
    virtual bool try_encode_feature_transpose_concat(
        Program& program, const FeatureTransposeConcatJob& job) {
        (void)program;
        (void)job;
        return false;
    }
    // Raw INT8 convolution primitive. Optional: implementations that do not
    // support native int8 reject it instead of emulating it.
    virtual void encode_conv2d_int8(Program& program,
                                    const Int8Conv2dJob& job) {
        (void)program;
        (void)job;
        throw Error(ErrorCode::Unsupported,
                    "INT8 convolution is not supported for this SoC");
    }

    // The plan only reads the geometry fields of the job (buffer pointers may
    // be null).  It lets the public host-weight conv API keep SoC-specific
    // channel tiling inside the architecture backend.
    virtual Conv2dChannelPlan conv2d_channel_plan(const Conv2dJob& job) const = 0;
    // Optional SoC capabilities used by graph frontends to select fused
    // paths without hard-coding SoC names.
    virtual bool supports_scaled_silu() const { return false; }
    // Direct FP16 SiLU output with a constant offset (RK3588 host-weight path).
    virtual bool supports_silu_direct_offset() const { return false; }
    // Constant added to host API conv biases to keep the direct SiLU LUT
    // input away from zero (the backend's table is built for x + shift).
    virtual float conv_silu_bias_shift() const { return 0.0f; }
    virtual bool supports_conv2d_add() const { return false; }
    virtual bool supports_int8_conv2d() const { return false; }
    // Optional backend path for y = x * sigmoid(x) over an FP16 feature.
    // `temp` has the same shape as `output` and is backend scratch. Returns
    // true when the backend encoded the whole operation; false keeps the
    // generic Sigmoid + elementwise Mul fallback.
    virtual bool encode_silu(Program& program, const Buffer& input,
                             const Buffer& temp, const Buffer& output,
                             uint32_t c, uint32_t h, uint32_t w) {
        (void)program;
        (void)input;
        (void)temp;
        (void)output;
        (void)c;
        (void)h;
        (void)w;
        return false;
    }
    // True when the native MatMul B layout for [N][K] is also a valid 1x1
    // dense convolution weight layout (so the B buffer can be reused as conv
    // weights without repacking).
    virtual bool matmul_b_as_conv_weight_supported(std::uint32_t k,
                                                   std::uint32_t n) const {
        (void)k;
        (void)n;
        return false;
    }
    virtual std::uint32_t feature_channel_atom() const { return 0; }
    // True when encode_feature_transpose_concat has an optimized combined
    // path for at least some shapes.  Callers use this to choose between a
    // concatenated transpose and per-input transposes into channel views.
    virtual bool supports_feature_transpose_concat() const { return false; }

    // Host-side layout codecs. The public Device helpers dispatch here so
    // SoC-specific plane atoms and weight permutations stay in the backend.
    virtual std::vector<std::uint16_t> pack_feature_nchw_fp32(
        const std::vector<float>& src, uint32_t c, uint32_t h, uint32_t w,
        FeatureLayout layout) const = 0;
    virtual std::vector<float> unpack_feature_to_nchw_fp32(
        const std::vector<std::uint16_t>& src, uint32_t c, uint32_t h,
        uint32_t w, FeatureLayout layout) const = 0;
    virtual std::vector<std::uint16_t> pack_conv_weight_fp16(
        const std::vector<float>& src, uint32_t n, uint32_t c,
        uint32_t kernel) const = 0;
    virtual std::vector<std::uint16_t> pack_depthwise_weight_fp16(
        const std::vector<float>& src, uint32_t c, uint32_t kernel) const = 0;
    virtual std::vector<std::uint16_t> pack_matmul_weight_fp16(
        const std::vector<float>& src, uint32_t k, uint32_t n) const = 0;
    virtual std::vector<std::uint16_t> pack_compact_c3_nchw_fp16(
        const std::vector<float>& src, uint32_t h, uint32_t w) const = 0;
    virtual std::vector<std::uint16_t> pack_conv_weight_c3_fp16(
        const std::vector<float>& src, uint32_t n, uint32_t kernel) const = 0;

    // INT8 feature/weight host layout helpers. Implementations without native
    // int8 support reject these queries.
    virtual std::size_t int8_feature_storage_bytes(
        std::uint32_t c, std::uint32_t h, std::uint32_t w) const {
        (void)c; (void)h; (void)w;
        throw Error(ErrorCode::Unsupported,
                    "INT8 feature storage is not supported for this SoC");
    }
    virtual std::size_t int32_feature_storage_bytes(
        std::uint32_t c, std::uint32_t h, std::uint32_t w) const {
        (void)c; (void)h; (void)w;
        throw Error(ErrorCode::Unsupported,
                    "INT32 feature storage is not supported for this SoC");
    }
    virtual std::size_t int8_conv_weight_storage_bytes(
        std::uint32_t n, std::uint32_t c, std::uint32_t kernel) const {
        (void)n; (void)c; (void)kernel;
        throw Error(ErrorCode::Unsupported,
                    "INT8 convolution weight storage is not supported for this SoC");
    }
    virtual std::vector<std::int8_t> pack_int8_feature_nchw(
        const std::vector<std::int8_t>& src, std::uint32_t c,
        std::uint32_t h, std::uint32_t w) const {
        (void)src; (void)c; (void)h; (void)w;
        throw Error(ErrorCode::Unsupported,
                    "INT8 feature packing is not supported for this SoC");
    }
    virtual std::vector<std::int8_t> pack_conv_weight_int8(
        const std::vector<std::int8_t>& src, std::uint32_t n,
        std::uint32_t c, std::uint32_t kernel) const {
        (void)src; (void)n; (void)c; (void)kernel;
        throw Error(ErrorCode::Unsupported,
                    "INT8 convolution weight packing is not supported for this SoC");
    }
    virtual std::vector<std::int32_t> unpack_int32_feature_nchw(
        const std::vector<std::int32_t>& src, std::uint32_t c,
        std::uint32_t h, std::uint32_t w) const {
        (void)src; (void)c; (void)h; (void)w;
        throw Error(ErrorCode::Unsupported,
                    "INT32 feature unpacking is not supported for this SoC");
    }

    // Physical storage bytes of one FP16 feature sample [C][H][W] in the
    // requested plane layout. Used by Device::create_feature_tensor.
    virtual std::size_t feature_storage_bytes(
        uint32_t c, uint32_t h, uint32_t w, FeatureLayout layout) const = 0;

    // Byte size of the packed compact C=3 input buffer.
    virtual std::size_t compact_c3_storage_bytes(
        uint32_t h, uint32_t w) const = 0;

    // Byte size of the destination buffer for pack_matmul_b_transposed with
    // source layout [N][K].
    virtual std::size_t matmul_b_storage_bytes(
        uint32_t n, uint32_t k) const = 0;
};

std::unique_ptr<Architecture> make_architecture(Soc soc);

}  // namespace arch
}  // namespace rknpu

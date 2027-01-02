// device.hpp - device memory, logical tensors and the RKNPU context
#pragma once

#include "capability.hpp"
#include "error.hpp"
#include "types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rknpu {

namespace detail {
struct BufferState;
struct DeviceState;
struct TensorState;
struct BufferAccess;
struct DeviceAccess;
struct ProgramAccess;
}  // namespace detail

class Device;

struct DeviceInfo {
    std::string node;
    Soc soc = Soc::Unknown;
    uint32_t npu_cores = 0;
    int drm_major = 0;
    int drm_minor = 0;
    int drm_patchlevel = 0;
    uint32_t driver_version = 0;
    bool iommu_enabled = false;
};

// Optional overrides for Device::open. An unknown SoC means auto-detection
// from the device tree; an empty node scans the DRM nodes.
struct OpenOptions {
    std::string node;
    Soc soc = Soc::Unknown;
};

// A page-sized device allocation. Buffer handles are copyable and keep the
// device context and allocation alive. The CPU mapping is not exposed; use
// write/read so bounds checks and future cache maintenance stay in one place.
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = default;
    Buffer(Buffer&&) noexcept = default;
    Buffer& operator=(const Buffer&) = default;
    Buffer& operator=(Buffer&&) noexcept = default;
    ~Buffer();

    bool valid() const noexcept;
    std::size_t size_bytes() const noexcept;

    void write(const void* src, std::size_t bytes, std::size_t offset = 0) const;
    void read(void* dst, std::size_t bytes, std::size_t offset = 0) const;

private:
    explicit Buffer(std::shared_ptr<detail::BufferState> state);
    Buffer(std::shared_ptr<detail::BufferState> state, std::size_t offset_bytes,
           std::size_t size_bytes);

    std::shared_ptr<detail::BufferState> state_;
    std::size_t offset_bytes_ = 0;
    std::size_t size_ = 0;

    friend class Device;
    friend struct detail::BufferAccess;
    friend struct detail::DeviceAccess;
};

// A typed view over a Buffer. The logical shape and dtype are public; the
// physical layout used by an operator is owned by the library.
class Tensor {
public:
    Tensor() = default;
    Tensor(const Tensor&) = default;
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(const Tensor&) = default;
    Tensor& operator=(Tensor&&) noexcept = default;
    ~Tensor();

    bool valid() const noexcept;
    const TensorInfo& info() const;
    const Buffer& buffer() const;
    std::size_t offset_bytes() const noexcept;
    std::size_t element_count() const;
    // Number of physical storage bytes in the tensor view. For Contiguous
    // tensors this is the logical byte count; for Feature tensors it includes
    // architecture plane padding.
    std::size_t bytes() const;
    TensorKind kind() const;

private:
    explicit Tensor(std::shared_ptr<detail::TensorState> state);

    std::shared_ptr<detail::TensorState> state_;

    friend class Device;
    friend struct detail::ProgramAccess;
};

class Device {
public:
    Device() = default;
    Device(const Device&) = default;
    Device(Device&&) noexcept = default;
    Device& operator=(const Device&) = default;
    Device& operator=(Device&&) noexcept = default;
    ~Device();

    // Open the first RKNPU DRM node. /dev/dri/card* is preferred because the
    // vendor runtime uses the primary node; renderD* is the fallback for
    // setups that only grant render-node access.
    static Device open();
    // Open one explicit render node.
    static Device open(const std::string& node);
    // Open with explicit node and/or SoC override.
    static Device open(const OpenOptions& options);

    bool valid() const noexcept;
    const DeviceInfo& info() const;
    // SoC capability queries for optional fused/graph optimizations.
    bool supports_scaled_silu() const;
    bool supports_silu_direct_offset() const;
    // Internal bias shift the direct-offset SiLU convolution needs in its
    // hardware bias (RK3588 uses 100). Host-weight APIs apply it internally;
    // callers of the raw compact C=3 API must add it to the bias buffer.
    float conv_silu_bias_shift() const;
    bool supports_conv2d_add() const;
    bool supports_int8_conv2d() const;
    // Query whether the active architecture would split a dense/depthwise
    // convolution across input-channel chunks for CBUF feasibility.
    bool conv2d_requires_channel_tiling(uint32_t h, uint32_t w, uint32_t cin,
                                        uint32_t cout, uint32_t kernel,
                                        uint32_t stride, uint32_t pad_top,
                                        uint32_t pad_left,
                                        bool depthwise) const;
    bool matmul_b_as_conv_weight_supported(uint32_t k, uint32_t n) const;
    // True when Program::transpose_feature_concat has an optimized combined
    // path (not merely the per-input fallback).
    bool supports_feature_transpose_concat() const;

    // Allocate host-visible, non-cacheable device memory. The driver rounds
    // the size up to a page; size_bytes() reports the actual allocation.
    Buffer allocate(std::size_t bytes);

    // Allocate a contiguous tensor with a fresh buffer.
    Tensor create_tensor(const TensorInfo& info);

    // Allocate one FP16 feature sample of logical shape [C][H][W] in the
    // architecture's aligned C2 storage. Public feature operators exchange
    // these tensors; shape validation is deferred to each operator.
    Tensor create_feature_tensor(const Shape& shape);
    // Zero-copy Feature view at a byte offset inside an existing buffer. The
    // view's storage matches an aligned FP16 Feature [C][H][W] and is validated
    // against the underlying allocation; ops use the view's base address.
    Tensor create_feature_view(const Buffer& buffer, const Shape& shape,
                               std::size_t offset_bytes = 0) const;
    // Zero-copy Feature view starting at a channel offset inside a larger
    // Feature buffer.  The offset is interpreted in the SoC's channel atom
    // layout, so callers do not need to know plane-byte formulas.
    Tensor create_feature_channel_view(const Buffer& buffer, const Shape& shape,
                                       uint32_t channel_offset) const;

    // Zero-copy view of a Feature tensor with another [C][H][W] shape.
    // The channel count and H*W must be preserved (the aligned C2 storage is
    // byte-identical), e.g. [C][20][20] <-> [C][400][1].
    Tensor reshape_feature(const Tensor& feature, const Shape& shape);

    // Host I/O for feature tensors. The host data is one NCHW sample
    // [C][H][W] in FP32; the library packs/unpacks the architecture's aligned
    // FP16 plane layout. These are host data conversions, not compute
    // fallbacks.
    void write_feature(const Tensor& tensor, const std::vector<float>& nchw);
    std::vector<float> read_feature(const Tensor& tensor) const;

    // Create a tensor view into an existing buffer.
    Tensor create_tensor(const Buffer& buffer, const TensorInfo& info,
                         std::size_t offset_bytes = 0);

    // Raw contiguous I/O. Feature tensors are rejected here; use
    // write_feature/read_feature (or tensor.buffer() for explicit physical
    // access).
    void write(const Tensor& tensor, const void* src);
    void read(const Tensor& tensor, void* dst) const;

    // Host-side layout and weight-packing helpers for the architecture
    // selected by this device. These functions only rearrange/convert host
    // data for the internal operator layouts; they are not CPU operator
    // fallbacks. They throw Unsupported on architectures whose layout codec
    // has not been implemented. Both RK356x and RK3588 support all helpers
    // below.
    //
    // NCHW feature source is a single sample [C][H][W] in FP32. The packed
    // feature is FP16 in the backend's native planar layout. RK356x requires
    // C to be a multiple of its 4-channel atom; RK3588 accepts any logical C
    // and pads storage to the next 8-channel atom. RK3588 feature storage is
    // [align8(C)/8][H][W][8] with no plane tail padding; RK356x uses
    // [C/4][align4(H*W)][4] for Aligned.
    std::vector<std::uint16_t> pack_feature_nchw_fp32(
        const std::vector<float>& src, uint32_t c, uint32_t h, uint32_t w,
        FeatureLayout layout) const;
    std::vector<float> unpack_feature_to_nchw_fp32(
        const std::vector<std::uint16_t>& src, uint32_t c, uint32_t h,
        uint32_t w, FeatureLayout layout) const;

    // First-layer compact C=3 input: NCHW FP32 [3][H][W] -> NHWC FP16 with
    // every row stored as ceil(3*W/4) groups of four FP16 elements (the tail
    // of the last group is zero). This is the RK356x compact hardware input
    // layout, not a padded C=16 feature.
    std::vector<std::uint16_t> pack_compact_c3_nchw_fp16(
        const std::vector<float>& src, uint32_t h, uint32_t w) const;
    // Byte size of the compact C=3 buffer returned by
    // pack_compact_c3_nchw_fp16 (layout is SoC-specific).
    std::size_t compact_c3_storage_bytes(uint32_t h, uint32_t w) const;
    // Normal [N][3][K][K] FP32 conv weights -> compact FP16 layout
    // [N/8][K*K][8][4], with channel 3 zero-filled. Requires N%8==0.
    std::vector<std::uint16_t> pack_conv_weight_c3_fp16(
        const std::vector<float>& src, uint32_t n, uint32_t kernel) const;

    // Normal [N][C][K][K] FP32 dense conv weights -> native FP16 layout
    // [Npad/8][Cpad/16][K*K][8][16]. Requires C%16==0 or C==8 and N%8==0 or
    // N==4; low-channel tails are zero-padded to C=16/N=8.
    std::vector<std::uint16_t> pack_conv_weight_fp16(
        const std::vector<float>& src, uint32_t n, uint32_t c,
        uint32_t kernel) const;
    // Normal [C][K][K] FP32 depthwise weights -> backend native FP16 layout
    // ([C/16][K*K][16] on RK356x; [ceil(C/32)][K*K][32] on RK3588).
    // Requires C%16==0 on RK356x and C%8==0 on RK3588. On RK3588 a
    // C%32==24 tail group is zero-padded to a full 32-channel group, so the
    // returned size is align32(C)*K*K.
    std::vector<std::uint16_t> pack_depthwise_weight_fp16(
        const std::vector<float>& src, uint32_t c, uint32_t kernel) const;
    // Normal [K][N] FP32 MatMul B weights -> backend native FP16 layout.
    // RK356x: [N/8][K/16][8][16]. RK3588:
    // [align32(N)/16][align32(K)/32][16][32], with padding zeroed and a
    // padded destination size of align32(K)*align32(N). Requires K%16==0 and
    // N%8==0. RK3588 native-A MatMul accepts K%16 (zero-padded K) and N%8
    // (extra output channels use the feature tail); normal A still needs
    // K%32.
    std::vector<std::uint16_t> pack_matmul_weight_fp16(
        const std::vector<float>& src, uint32_t k, uint32_t n) const;

    // Byte size of the destination buffer for Program::pack_matmul_b_transposed
    // with a contiguous [N][K] source.  Includes the SoC-specific padding.
    std::size_t matmul_b_storage_bytes(uint32_t n, uint32_t k) const;

    // INT8 raw-convolution layout helpers. The int8 feature store uses C2=16
    // bytes and pads the input channel count to a 32-channel weight group; the
    // raw INT32 output uses C2=4 and pads output channels to 32. The host
    // helpers expose the same padded physical storage Program::conv2d_int8
    // expects, while unpack returns only the logical NCHW values.
    std::size_t int8_feature_storage_bytes(uint32_t c, uint32_t h,
                                           uint32_t w) const;
    std::size_t int32_feature_storage_bytes(uint32_t c, uint32_t h,
                                            uint32_t w) const;
    std::size_t int8_conv_weight_storage_bytes(uint32_t n, uint32_t c,
                                               uint32_t kernel) const;
    std::vector<std::int8_t> pack_int8_feature_nchw(
        const std::vector<std::int8_t>& src, uint32_t c, uint32_t h,
        uint32_t w) const;
    std::vector<std::int8_t> pack_conv_weight_int8(
        const std::vector<std::int8_t>& src, uint32_t n, uint32_t c,
        uint32_t kernel) const;
    std::vector<std::int32_t> unpack_int32_feature_nchw(
        const Buffer& src, uint32_t c, uint32_t h, uint32_t w) const;

private:
    explicit Device(std::shared_ptr<detail::DeviceState> state);

    std::shared_ptr<detail::DeviceState> state_;

    friend struct detail::DeviceAccess;
    friend struct detail::ProgramAccess;
};

}  // namespace rknpu

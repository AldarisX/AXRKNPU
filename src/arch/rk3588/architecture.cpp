#include "arch/rk3588/architecture.hpp"

#include "arch/rk3588/encoders.hpp"
#include "arch/rk3588/layout.hpp"

#include "rknpu/error.hpp"

namespace rknpu::arch {

namespace {

class Rk3588Architecture final : public Architecture {
public:
    Rk3588Architecture() {
        profile_.soc = Soc::Rk3588;
        profile_.name = "rk3588";
        profile_.cores = 3;
        profile_.cbuf_banks = 12;
        profile_.cbuf_bank_bytes = 32768;
        profile_.default_core_mask = 1;
        profile_.subcore_task_slots = 5;
        // From the public RK3588 register notes; still unverified on a board
        // through this library.
        pc_chain_.amount_scale = 2;
    }

    const MachineProfile& profile() const noexcept override {
        return profile_;
    }

    const PcChainSpec& pc_chain() const noexcept override {
        return pc_chain_;
    }

    void encode_conv2d(Program& program, const Conv2dJob& job) override {
        rk3588::encode_conv2d(program, job);
    }

    void encode_conv2d_int8(Program& program,
                            const Int8Conv2dJob& job) override {
        rk3588::encode_conv2d_int8(program, job);
    }

    void encode_matmul(Program& program, const MatMulJob& job) override {
        rk3588::encode_matmul(program, job);
    }

    void encode_pool2d(Program& program, const Pool2dJob& job) override {
        rk3588::encode_pool2d(program, job);
    }

    void encode_upsample(Program& program, const UpsampleJob& job) override {
        rk3588::encode_upsample(program, job);
    }

    void encode_concat(Program& program, const ConcatJob& job) override {
        rk3588::encode_concat(program, job);
    }

    void encode_split(Program& program, const SplitJob& job) override {
        rk3588::encode_split(program, job);
    }

    void encode_elementwise(Program& program, const ElementwiseJob& job) override {
        rk3588::encode_elementwise(program, job);
    }

    void encode_activation(Program& program, const ActivationJob& job) override {
        rk3588::encode_activation(program, job);
    }

    void encode_softmax(Program& program, const SoftmaxJob& job) override {
        rk3588::encode_softmax(program, job);
    }

    void encode_matmul_b_pack(Program& program,
                              const MatMulBPackJob& job) override {
        rk3588::encode_matmul_b_pack(program, job);
    }

    void encode_layout_transform(Program& program,
                                 const LayoutTransformJob& job) override {
        rk3588::encode_layout_transform(program, job);
    }

    void encode_feature_transpose(Program& program,
                                  const FeatureTransposeJob& job) override {
        rk3588::encode_feature_transpose(program, job);
    }
    bool try_encode_feature_transpose_concat(
        Program& program, const FeatureTransposeConcatJob& job) override {
        return rk3588::try_encode_feature_transpose_concat(program, job);
    }

    bool supports_scaled_silu() const override { return false; }
    bool supports_silu_direct_offset() const override { return true; }
    float conv_silu_bias_shift() const override { return 100.0f; }
    bool encode_silu(Program& program, const Buffer& input,
                     const Buffer& temp, const Buffer& output, uint32_t c,
                     uint32_t h, uint32_t w) override {
        return rk3588::encode_silu(program, input, temp, output, c, h, w);
    }
    bool supports_conv2d_add() const override { return true; }
    bool supports_int8_conv2d() const override { return true; }
    bool matmul_b_as_conv_weight_supported(std::uint32_t k,
                                           std::uint32_t n) const override {
        // Conv weight layout requires full N0=16 and K0=32 atoms.
        return k != 0 && n != 0 && k % 32u == 0 && n % 16u == 0;
    }
    std::uint32_t feature_channel_atom() const override { return 8u; }
    bool supports_feature_transpose_concat() const override { return true; }

    Conv2dChannelPlan conv2d_channel_plan(
        const Conv2dJob& job) const override {
        return rk3588::conv2d_channel_plan(job);
    }

    std::vector<std::uint16_t> pack_feature_nchw_fp32(
        const std::vector<float>& src, uint32_t c, uint32_t h, uint32_t w,
        FeatureLayout layout) const override {
        return rk3588::pack_feature_nchw_fp32(src, c, h, w, layout);
    }
    std::vector<float> unpack_feature_to_nchw_fp32(
        const std::vector<std::uint16_t>& src, uint32_t c, uint32_t h,
        uint32_t w, FeatureLayout layout) const override {
        return rk3588::unpack_feature_to_nchw_fp32(src, c, h, w, layout);
    }
    std::vector<std::uint16_t> pack_conv_weight_fp16(
        const std::vector<float>& src, uint32_t n, uint32_t c,
        uint32_t kernel) const override {
        return rk3588::pack_conv_weight_fp16(src, n, c, kernel);
    }
    std::vector<std::uint16_t> pack_depthwise_weight_fp16(
        const std::vector<float>& src, uint32_t c,
        uint32_t kernel) const override {
        return rk3588::pack_depthwise_weight_fp16(src, c, kernel);
    }
    std::vector<std::uint16_t> pack_matmul_weight_fp16(
        const std::vector<float>& src, uint32_t k, uint32_t n) const override {
        return rk3588::pack_matmul_weight_fp16(src, k, n);
    }

    std::vector<std::uint16_t> pack_compact_c3_nchw_fp16(
        const std::vector<float>& src, uint32_t h, uint32_t w) const override {
        return rk3588::pack_compact_c3_nchw_fp16(src, h, w);
    }
    std::vector<std::uint16_t> pack_conv_weight_c3_fp16(
        const std::vector<float>& src, uint32_t n,
        uint32_t kernel) const override {
        return rk3588::pack_conv_weight_c3_fp16(src, n, kernel);
    }
    std::size_t feature_storage_bytes(
        uint32_t c, uint32_t h, uint32_t w,
        FeatureLayout layout) const override {
        return rk3588::feature_storage_bytes(c, h, w, layout);
    }
    std::size_t compact_c3_storage_bytes(
        uint32_t h, uint32_t w) const override {
        return rk3588::compact_c3_storage_bytes(h, w);
    }
    std::size_t matmul_b_storage_bytes(
        uint32_t n, uint32_t k) const override {
        return rk3588::matmul_b_storage_bytes(n, k);
    }

    std::size_t int8_feature_storage_bytes(
        uint32_t c, uint32_t h, uint32_t w) const override {
        return rk3588::int8_feature_storage_bytes(c, h, w);
    }
    std::size_t int32_feature_storage_bytes(
        uint32_t c, uint32_t h, uint32_t w) const override {
        return rk3588::int32_feature_storage_bytes(c, h, w);
    }
    std::size_t int8_conv_weight_storage_bytes(
        uint32_t n, uint32_t c, uint32_t kernel) const override {
        return rk3588::int8_conv_weight_storage_bytes(n, c, kernel);
    }
    std::vector<std::int8_t> pack_int8_feature_nchw(
        const std::vector<std::int8_t>& src, uint32_t c, uint32_t h,
        uint32_t w) const override {
        return rk3588::pack_int8_feature_nchw(src, c, h, w);
    }
    std::vector<std::int8_t> pack_conv_weight_int8(
        const std::vector<std::int8_t>& src, uint32_t n, uint32_t c,
        uint32_t kernel) const override {
        return rk3588::pack_conv_weight_int8(src, n, c, kernel);
    }
    std::vector<std::int32_t> unpack_int32_feature_nchw(
        const std::vector<std::int32_t>& src, uint32_t c, uint32_t h,
        uint32_t w) const override {
        return rk3588::unpack_int32_feature_nchw(src, c, h, w);
    }

private:
    MachineProfile profile_;
    PcChainSpec pc_chain_{};
};

}  // namespace

std::unique_ptr<Architecture> make_rk3588_architecture() {
    return std::make_unique<Rk3588Architecture>();
}

}  // namespace rknpu::arch

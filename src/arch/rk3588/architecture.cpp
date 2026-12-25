#include "arch/rk3588/architecture.hpp"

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

    void encode_conv2d(Program&, const Conv2dJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 convolution encoder is not implemented or verified");
    }

    void encode_matmul(Program&, const MatMulJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 matmul encoder is not implemented or verified");
    }

    void encode_pool2d(Program&, const Pool2dJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 pooling encoder is not implemented or verified");
    }

    void encode_upsample(Program&, const UpsampleJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 upsample encoder is not implemented or verified");
    }

    void encode_concat(Program&, const ConcatJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 concat encoder is not implemented or verified");
    }

    void encode_split(Program&, const SplitJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 split encoder is not implemented or verified");
    }

    void encode_elementwise(Program&, const ElementwiseJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 elementwise encoder is not implemented or verified");
    }

    void encode_activation(Program&, const ActivationJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "RK3588 activation encoder is not implemented or verified");
    }

    void encode_softmax(Program&, const SoftmaxJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "Softmax is not implemented for this SoC");
    }

    void encode_matmul_b_pack(Program&, const MatMulBPackJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "MatMul B packing is not implemented for this SoC");
    }

    void encode_layout_transform(Program&, const LayoutTransformJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "feature/normal layout transform is not implemented for this SoC");
    }

    void encode_feature_transpose(Program&, const FeatureTransposeJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "feature transpose is not implemented for this SoC");
    }

    std::vector<std::uint16_t> pack_feature_nchw_fp32(
        const std::vector<float>&, uint32_t, uint32_t, uint32_t,
        FeatureLayout) const override {
        throw Error(ErrorCode::Unsupported,
                    "layout/weight packing is not implemented for this SoC");
    }
    std::vector<float> unpack_feature_to_nchw_fp32(
        const std::vector<std::uint16_t>&, uint32_t, uint32_t, uint32_t,
        FeatureLayout) const override {
        throw Error(ErrorCode::Unsupported,
                    "layout/weight packing is not implemented for this SoC");
    }
    std::vector<std::uint16_t> pack_conv_weight_fp16(
        const std::vector<float>&, uint32_t, uint32_t, uint32_t) const override {
        throw Error(ErrorCode::Unsupported,
                    "layout/weight packing is not implemented for this SoC");
    }
    std::vector<std::uint16_t> pack_depthwise_weight_fp16(
        const std::vector<float>&, uint32_t, uint32_t) const override {
        throw Error(ErrorCode::Unsupported,
                    "layout/weight packing is not implemented for this SoC");
    }
    std::vector<std::uint16_t> pack_matmul_weight_fp16(
        const std::vector<float>&, uint32_t, uint32_t) const override {
        throw Error(ErrorCode::Unsupported,
                    "layout/weight packing is not implemented for this SoC");
    }

    std::vector<std::uint16_t> pack_compact_c3_nchw_fp16(
        const std::vector<float>&, uint32_t, uint32_t) const override {
        throw Error(ErrorCode::Unsupported,
                    "layout/weight packing is not implemented for this SoC");
    }
    std::vector<std::uint16_t> pack_conv_weight_c3_fp16(
        const std::vector<float>&, uint32_t, uint32_t) const override {
        throw Error(ErrorCode::Unsupported,
                    "layout/weight packing is not implemented for this SoC");
    }
    std::size_t feature_storage_bytes(
        uint32_t, uint32_t, uint32_t, FeatureLayout) const override {
        throw Error(ErrorCode::Unsupported,
                    "feature storage sizing is not implemented for this SoC");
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

#include "arch/machine.hpp"

#include "arch/rk356x/architecture.hpp"
#include "arch/rk3588/architecture.hpp"

#include "rknpu/error.hpp"

namespace rknpu::arch {

namespace {

class UnknownArchitecture final : public Architecture {
public:
    const MachineProfile& profile() const noexcept override {
        return profile_;
    }

    const PcChainSpec& pc_chain() const noexcept override {
        return pc_chain_;
    }

    void encode_conv2d(Program&, const Conv2dJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "no verified architecture backend for this SoC");
    }

    void encode_matmul(Program&, const MatMulJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "no verified architecture backend for this SoC");
    }

    void encode_pool2d(Program&, const Pool2dJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "no verified architecture backend for this SoC");
    }

    void encode_upsample(Program&, const UpsampleJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "no verified architecture backend for this SoC");
    }

    void encode_concat(Program&, const ConcatJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "no verified architecture backend for this SoC");
    }

    void encode_split(Program&, const SplitJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "no verified architecture backend for this SoC");
    }

    void encode_elementwise(Program&, const ElementwiseJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "no verified architecture backend for this SoC");
    }

    void encode_activation(Program&, const ActivationJob&) override {
        throw Error(ErrorCode::Unsupported,
                    "no verified architecture backend for this SoC");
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

    Conv2dChannelPlan conv2d_channel_plan(const Conv2dJob&) const override {
        return Conv2dChannelPlan{};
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
    std::size_t compact_c3_storage_bytes(uint32_t, uint32_t) const override {
        throw Error(ErrorCode::Unsupported,
                    "compact C3 storage sizing is not implemented for this SoC");
    }
    std::size_t matmul_b_storage_bytes(uint32_t, uint32_t) const override {
        throw Error(ErrorCode::Unsupported,
                    "MatMul B storage sizing is not implemented for this SoC");
    }

private:
    MachineProfile profile_{};
    PcChainSpec pc_chain_{};
};

}  // namespace

std::unique_ptr<Architecture> make_architecture(Soc soc) {
    switch (soc) {
        case Soc::Rk3566:
        case Soc::Rk3568:
            return make_rk356x_architecture(soc);
        case Soc::Rk3588:
            return make_rk3588_architecture();
        case Soc::Unknown:
            break;
    }
    return std::make_unique<UnknownArchitecture>();
}

}  // namespace rknpu::arch

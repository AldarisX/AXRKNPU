#include "arch/rk356x/architecture.hpp"

#include "arch/rk356x/encoders.hpp"

#include <stdexcept>

namespace rknpu::arch {

namespace {

class Rk356xArchitecture final : public Architecture {
public:
    explicit Rk356xArchitecture(Soc soc) {
        profile_.soc = soc;
        profile_.name = "rk356x";
        profile_.cores = 1;
        profile_.cbuf_banks = 8;
        profile_.cbuf_bank_bytes = 32768;
        profile_.default_core_mask = 1;
        profile_.mem_alloc_flags = 0x403;
        profile_.mem_core_mask = 1;
    }

    const MachineProfile& profile() const noexcept override {
        return profile_;
    }

    const PcChainSpec& pc_chain() const noexcept override {
        return pc_chain_;
    }

    void encode_conv2d(Program& program, const Conv2dJob& job) override {
        rk356x::encode_conv2d(program, job);
    }

    void encode_matmul(Program& program, const MatMulJob& job) override {
        rk356x::encode_matmul(program, job);
    }

    void encode_pool2d(Program& program, const Pool2dJob& job) override {
        rk356x::encode_pool2d(program, job);
    }

    void encode_upsample(Program& program, const UpsampleJob& job) override {
        rk356x::encode_upsample(program, job);
    }

    void encode_concat(Program& program, const ConcatJob& job) override {
        rk356x::encode_concat(program, job);
    }

    void encode_split(Program& program, const SplitJob& job) override {
        rk356x::encode_split(program, job);
    }

    void encode_elementwise(Program& program, const ElementwiseJob& job) override {
        rk356x::encode_elementwise(program, job);
    }
    void encode_activation(Program& program, const ActivationJob& job) override {
        rk356x::encode_activation(program, job);
    }
    void encode_softmax(Program& program, const SoftmaxJob& job) override {
        rk356x::encode_softmax(program, job);
    }
    void encode_matmul_b_pack(Program& program,
                              const MatMulBPackJob& job) override {
        rk356x::encode_matmul_b_pack(program, job);
    }

    void encode_layout_transform(Program& program,
                                 const LayoutTransformJob& job) override {
        rk356x::encode_layout_transform(program, job);
    }

    void encode_feature_transpose(Program& program,
                                  const FeatureTransposeJob& job) override {
        rk356x::encode_feature_transpose(program, job);
    }

    bool supports_scaled_silu() const override { return true; }
    bool supports_conv2d_add() const override { return true; }
    bool matmul_b_as_conv_weight_supported(std::uint32_t k,
                                           std::uint32_t n) const override {
        return k != 0 && n != 0 && k % 16u == 0 && n % 8u == 0;
    }
    std::uint32_t feature_channel_atom() const override { return 4u; }

    Conv2dChannelPlan conv2d_channel_plan(
        const Conv2dJob& job) const override {
        Conv2dChannelPlan plan;
        if (job.depthwise || job.compact_c3 || job.cin < 32u ||
            job.cin % 16u != 0 || job.w == 0) {
            return plan;
        }
        const std::int64_t limit =
            static_cast<std::int64_t>(job.w) *
            (static_cast<std::int64_t>(job.cin / 16u) - 1);
        if (limit <= 2047) return plan;
        plan.required = true;
        if (job.cout % 16u != 0) return plan;  // required but unsupported
        const std::uint32_t max_groups =
            1u + 2047u / job.w;
        if (max_groups == 0) return plan;
        const std::uint32_t total_groups = job.cin / 16u;
        const std::uint32_t nchunks =
            (total_groups + max_groups - 1u) / max_groups;
        if (nchunks < 2u) return plan;
        const std::uint32_t base_groups = total_groups / nchunks;
        const std::uint32_t rem_groups = total_groups % nchunks;
        for (std::uint32_t i = 0; i < nchunks; ++i) {
            const std::uint32_t groups =
                base_groups + (i < rem_groups ? 1u : 0u);
            if (groups == 0 || groups > max_groups) {
                plan.chunks.clear();
                return plan;
            }
            plan.chunks.push_back(groups * 16u);
        }
        return plan;
    }

    std::vector<std::uint16_t> pack_feature_nchw_fp32(
        const std::vector<float>& src, uint32_t c, uint32_t h, uint32_t w,
        FeatureLayout layout) const override {
        return rk356x::pack_feature_nchw_fp32(src, c, h, w, layout);
    }
    std::vector<float> unpack_feature_to_nchw_fp32(
        const std::vector<std::uint16_t>& src, uint32_t c, uint32_t h,
        uint32_t w, FeatureLayout layout) const override {
        return rk356x::unpack_feature_to_nchw_fp32(src, c, h, w, layout);
    }
    std::vector<std::uint16_t> pack_conv_weight_fp16(
        const std::vector<float>& src, uint32_t n, uint32_t c,
        uint32_t kernel) const override {
        return rk356x::pack_conv_weight_fp16(src, n, c, kernel);
    }
    std::vector<std::uint16_t> pack_depthwise_weight_fp16(
        const std::vector<float>& src, uint32_t c, uint32_t kernel) const override {
        return rk356x::pack_depthwise_weight_fp16(src, c, kernel);
    }
    std::vector<std::uint16_t> pack_matmul_weight_fp16(
        const std::vector<float>& src, uint32_t k, uint32_t n) const override {
        return rk356x::pack_matmul_weight_fp16(src, k, n);
    }
    std::vector<std::uint16_t> pack_compact_c3_nchw_fp16(
        const std::vector<float>& src, uint32_t h, uint32_t w) const override {
        return rk356x::pack_compact_c3_nchw_fp16(src, h, w);
    }
    std::vector<std::uint16_t> pack_conv_weight_c3_fp16(
        const std::vector<float>& src, uint32_t n, uint32_t kernel) const override {
        return rk356x::pack_conv_weight_c3_fp16(src, n, kernel);
    }
    std::size_t feature_storage_bytes(
        uint32_t c, uint32_t h, uint32_t w,
        FeatureLayout layout) const override {
        return rk356x::feature_storage_bytes(c, h, w, layout);
    }
    std::size_t compact_c3_storage_bytes(
        uint32_t h, uint32_t w) const override {
        return rk356x::compact_c3_storage_bytes(h, w);
    }
    std::size_t matmul_b_storage_bytes(
        uint32_t n, uint32_t k) const override {
        return rk356x::matmul_b_storage_bytes(n, k);
    }

private:
    MachineProfile profile_;
    PcChainSpec pc_chain_{};
};

}  // namespace

std::unique_ptr<Architecture> make_rk356x_architecture(Soc soc) {
    if (soc != Soc::Rk3566 && soc != Soc::Rk3568) {
        throw std::invalid_argument("RK356x backend requires RK3566 or RK3568");
    }
    return std::make_unique<Rk356xArchitecture>(soc);
}

}  // namespace rknpu::arch

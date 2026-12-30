#include "rknpu/device.hpp"
#include "rknpu/error.hpp"
#include "rknpu/program.hpp"

#include "soc_gate.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

using rknpu::Buffer;
using rknpu::Device;
using rknpu::Error;
using rknpu::ErrorCode;
using rknpu::Int8Conv2dAttrs;
using rknpu::Program;

std::int8_t sample_in(std::size_t i) {
    return static_cast<std::int8_t>((i * 37u + 11u) % 127u - 63u);
}

std::int8_t sample_w(std::size_t i) {
    return static_cast<std::int8_t>((i * 53u + 7u) % 127u - 63u);
}

bool run_case(Device& device, const char* name, unsigned h, unsigned w,
              unsigned cin, unsigned cout, unsigned stride) {
    const unsigned k = 3, pad = 1;
    const unsigned hout = (h + 2 * pad - k) / stride + 1;
    const unsigned wout = (w + 2 * pad - k) / stride + 1;
    const std::size_t in_elems = static_cast<std::size_t>(cin) * h * w;
    const std::size_t w_elems = static_cast<std::size_t>(cout) * cin * k * k;
    const std::size_t out_elems = static_cast<std::size_t>(cout) * hout * wout;
    std::vector<std::int8_t> in(in_elems), wt(w_elems);
    for (std::size_t i = 0; i < in_elems; ++i) in[i] = sample_in(i);
    for (std::size_t i = 0; i < w_elems; ++i) wt[i] = sample_w(i);

    const std::vector<std::int8_t> packed_in =
        device.pack_int8_feature_nchw(in, cin, h, w);
    const std::vector<std::int8_t> packed_wt =
        device.pack_conv_weight_int8(wt, cout, cin, k);
    Buffer in_buf = device.allocate(device.int8_feature_storage_bytes(cin, h, w));
    Buffer wt_buf = device.allocate(device.int8_conv_weight_storage_bytes(cout, cin, k));
    Buffer out_buf = device.allocate(device.int32_feature_storage_bytes(cout, hout, wout));
    in_buf.write(packed_in.data(), packed_in.size());
    wt_buf.write(packed_wt.data(), packed_wt.size());

    Program program(device);
    Int8Conv2dAttrs attrs;
    attrs.h = h;
    attrs.w = w;
    attrs.cin = cin;
    attrs.cout = cout;
    attrs.kernel = k;
    attrs.stride = stride;
    attrs.pad_top = attrs.pad_bottom = pad;
    attrs.pad_left = attrs.pad_right = pad;
    program.conv2d_int8(in_buf, wt_buf, out_buf, attrs);
    program.submit();
    const std::vector<std::int32_t> got =
        device.unpack_int32_feature_nchw(out_buf, cout, hout, wout);

    std::size_t mismatches = 0;
    std::int64_t max_error = 0;
    for (unsigned oc = 0; oc < cout; ++oc) {
        for (unsigned oy = 0; oy < hout; ++oy) {
            for (unsigned ox = 0; ox < wout; ++ox) {
                std::int64_t expected = 0;
                for (unsigned ic = 0; ic < cin; ++ic) {
                    for (unsigned ky = 0; ky < k; ++ky) {
                        const int iy = static_cast<int>(oy) * static_cast<int>(stride) - static_cast<int>(pad) + static_cast<int>(ky);
                        if (iy < 0 || iy >= static_cast<int>(h)) continue;
                        for (unsigned kx = 0; kx < k; ++kx) {
                            const int ix = static_cast<int>(ox) * static_cast<int>(stride) - static_cast<int>(pad) + static_cast<int>(kx);
                            if (ix < 0 || ix >= static_cast<int>(w)) continue;
                            const std::int8_t a =
                                in[((static_cast<std::size_t>(ic) * h + static_cast<unsigned>(iy)) * w +
                                    static_cast<unsigned>(ix))];
                            const std::int8_t b =
                                wt[((static_cast<std::size_t>(oc) * cin + ic) * k + ky) * k + kx];
                            expected += static_cast<std::int64_t>(a) * static_cast<std::int64_t>(b);
                        }
                    }
                }
                const std::int32_t actual =
                    got[(static_cast<std::size_t>(oc) * hout + oy) * wout + ox];
                const std::int64_t error =
                    std::llabs(static_cast<std::int64_t>(actual) - expected);
                if (error != 0) ++mismatches;
                max_error = std::max(max_error, error);
            }
        }
    }
    std::printf("RK3588 int8 conv %-12s (%ux%ux%u->%u s%u): %zu/%zu mismatches, max error %lld\n",
                name, h, w, cin, cout, stride, mismatches, out_elems,
                static_cast<long long>(max_error));
    return mismatches == 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Device device;
        try {
            device = Device::open();
        } catch (const Error& error) {
            if (error.code() == ErrorCode::DeviceNotFound ||
                error.code() == ErrorCode::PermissionDenied) {
                std::printf("skipped: %s\n", error.what());
                return 77;
            }
            throw;
        }
        if (const int skipped = test_support::skip_unless_rk3588(device); skipped != 0) {
            return skipped;
        }
        if (!device.supports_int8_conv2d()) {
            std::printf("skipped: INT8 convolution is not reported by this device\n");
            return 77;
        }
        const char* filter = argc > 1 ? argv[1] : nullptr;
        bool ok = true;
        auto run = [&](const char* name, unsigned h, unsigned w, unsigned cin,
                       unsigned cout, unsigned stride) {
            if (filter != nullptr && std::strcmp(filter, name) != 0) return;
            ok = run_case(device, name, h, w, cin, cout, stride) && ok;
        };
        run("c16n16", 8, 8, 16, 16, 1);
        run("c8n8", 8, 8, 8, 8, 1);
        run("c48n48", 9, 10, 48, 48, 1);
        run("c16n16s2", 12, 12, 16, 16, 2);
        run("c64n32", 32, 32, 64, 32, 1);
        run("c80n80", 20, 20, 80, 80, 1);
        run("c512n64", 20, 20, 512, 64, 1);
        run("c256n256", 20, 20, 256, 256, 1);
        run("c64n64h80", 80, 80, 64, 64, 1);
        run("c16n32h320s2", 320, 320, 16, 32, 2);
        run("c384n64h40s2", 40, 40, 384, 64, 2);
        run("c320n64h40s2", 40, 40, 320, 64, 2);
        run("c384n576h40s2", 40, 40, 384, 576, 2);
        return ok ? 0 : 1;
    } catch (const Error& error) {
        std::fprintf(stderr, "RK3588 int8 conv test failed: %s\n", error.what());
        return 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "RK3588 int8 conv test failed: %s\n", error.what());
        return 1;
    }
}

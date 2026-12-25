// rknn_runner.cpp - development-only model runner for reference captures.
//
// Build against the local vendor runtime and run the generated synthetic
// models under an LD_PRELOAD buffer capture. This file is not linked by the
// operator library.
#include "rknn_api.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

std::vector<unsigned char> read_file(const char* path) {
    FILE* file = std::fopen(path, "rb");
    if (!file) {
        std::perror(path);
        std::exit(1);
    }
    std::fseek(file, 0, SEEK_END);
    const long length = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    std::vector<unsigned char> data(static_cast<std::size_t>(length));
    if (std::fread(data.data(), 1, data.size(), file) != data.size()) {
        std::perror("read");
        std::exit(1);
    }
    std::fclose(file);
    return data;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.rknn [out.bin]\n", argv[0]);
        return 2;
    }
    const auto model = read_file(argv[1]);
    rknn_context context = 0;
    int ret = rknn_init(&context, model.data(), model.size(), 0, nullptr);
    std::printf("init %d\n", ret);
    if (ret < 0) return 1;

    rknn_input_output_num counts{};
    rknn_query(context, RKNN_QUERY_IN_OUT_NUM, &counts, sizeof(counts));
    std::printf("in %u out %u\n", counts.n_input, counts.n_output);
    if (counts.n_input == 0 || counts.n_output == 0) return 1;

    rknn_tensor_attr input_attr{};
    input_attr.index = 0;
    rknn_query(context, RKNN_QUERY_INPUT_ATTR, &input_attr, sizeof(input_attr));
    std::printf("input dims:");
    for (unsigned i = 0; i < input_attr.n_dims; ++i) {
        std::printf(" %d", input_attr.dims[i]);
    }
    std::printf(" fmt=%d type=%d n_elems=%u\n", input_attr.fmt,
                input_attr.type, input_attr.n_elems);

    std::vector<float> input(input_attr.n_elems);
    for (unsigned i = 0; i < input_attr.n_elems; ++i) {
        input[i] = i < 1024 ? static_cast<float>(0.5 + i / 2048.0)
                            : static_cast<float>(1.0 + (i - 1024) / 1024.0);
    }
    rknn_input in{};
    in.index = 0;
    in.buf = input.data();
    in.size = input_attr.n_elems * sizeof(float);
    in.type = RKNN_TENSOR_FLOAT32;
    in.fmt = RKNN_TENSOR_NCHW;
    in.pass_through = 0;
    ret = rknn_inputs_set(context, 1, &in);
    std::printf("inputs_set %d\n", ret);
    if (ret < 0) return 1;

    ret = rknn_run(context, nullptr);
    std::printf("run %d\n", ret);
    if (ret < 0) return 1;

    std::vector<rknn_output> outputs(counts.n_output);
    for (auto& output : outputs) {
        output.want_float = 1;
        output.is_prealloc = 0;
    }
    ret = rknn_outputs_get(context, counts.n_output, outputs.data(), nullptr);
    std::printf("outputs_get %d\n", ret);
    if (ret < 0) return 1;

    if (argc > 2) {
        FILE* file = std::fopen(argv[2], "wb");
        if (file) {
            rknn_tensor_attr output_attr{};
            output_attr.index = 0;
            rknn_query(context, RKNN_QUERY_OUTPUT_ATTR, &output_attr,
                       sizeof(output_attr));
            std::fwrite(outputs[0].buf, sizeof(float), output_attr.n_elems, file);
            std::fclose(file);
        }
    }
    rknn_outputs_release(context, counts.n_output, outputs.data());
    rknn_destroy(context);
    return 0;
}

#include "model/face_head.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace babble::face {

namespace {
constexpr char kMagic[8] = {'B', 'B', 'L', 'H', 'E', 'A', 'D', '1'};
}

void FaceHead::apply(const float *feature, float *out) const {
    const size_t k = outputs.size();
    std::fill(out, out + k, 0.0f);
    for (size_t r = 0; r < rows; r++) {
        const float *row = &w[r * features];
        float sum[8] = {};   // Independent sums, so the compiler can use SIMD.
        size_t f = 0;
        for (; f + 8 <= features; f += 8)
            for (size_t i = 0; i < 8; i++)
                sum[i] += row[f + i] * feature[f + i];
        float z = b[r];
        for (; f < features; f++)
            z += row[f] * feature[f];
        for (float s : sum)
            z += s;
        const float y = 1.0f / (1.0f + std::exp(-z));
        for (size_t i = 0; i < k; i++)
            out[i] += p[r * k + i] * y;
    }
}

bool FaceHead::save(const std::filesystem::path &file) const {
    const std::string head =
        nlohmann::json{{"features", features}, {"rows", rows}, {"outputs", outputs}, {"seed", seed}}.dump();
    const std::filesystem::path tmp = file.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        const uint32_t n = uint32_t(head.size());
        f.write(kMagic, sizeof(kMagic));
        f.write(reinterpret_cast<const char *>(&n), sizeof(n));
        f.write(head.data(), std::streamsize(head.size()));
        for (const auto *v : {&w, &b, &p})
            f.write(reinterpret_cast<const char *>(v->data()), std::streamsize(v->size() * sizeof(float)));
        f.flush();
        if (!f)
            return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, file, ec);
    return !ec;
}

std::optional<FaceHead> FaceHead::load(const std::filesystem::path &file, std::string *error) {
    const auto fail = [&](const char *msg) {
        if (error)
            *error = file.filename().string() + ": " + msg;
        return std::nullopt;
    };
    std::ifstream f(file, std::ios::binary);
    if (!f)
        return fail("cannot open it");
    char magic[8];
    uint32_t n = 0;
    if (!f.read(magic, 8) || memcmp(magic, kMagic, 8) != 0 || !f.read(reinterpret_cast<char *>(&n), 4) || n > 65536)
        return fail("not a face model layer");
    std::string text(n, '\0');
    f.read(text.data(), n);
    const auto j = nlohmann::json::parse(text, nullptr, false);
    FaceHead h;
    try {
        h.features = j.at("features").get<size_t>();
        h.rows = j.at("rows").get<size_t>();
        h.outputs = j.at("outputs").get<std::vector<std::string>>();
        h.seed = j.value("seed", 0.5f);
    } catch (const std::exception &) {
        return fail("bad description");
    }
    if (!h.features || h.features > 4096 || !h.rows || h.rows > 1024 || h.outputs.empty() || h.outputs.size() > 1024)
        return fail("bad size");
    h.w.resize(h.rows * h.features);
    h.b.resize(h.rows);
    h.p.resize(h.rows * h.outputs.size());
    for (auto *v : {&h.w, &h.b, &h.p}) {
        if (!f.read(reinterpret_cast<char *>(v->data()), std::streamsize(v->size() * sizeof(float))))
            return fail("the file is cut off");
        if (!std::all_of(v->begin(), v->end(), [](float x) { return std::isfinite(x); }))
            return fail("bad values");
    }
    return h;
}

}

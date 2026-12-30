#include "train/face_adapt.h"

#include "model/face_shapes.h"
#include "model/image_ops.h"
#include "model/onnx_runner.h"
#include "train/trainer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>

namespace babble::train {

namespace {

constexpr int kEpochs = 40, kEpochSamples = 6000, kBatch = 256;
constexpr float kRate = 1e-3f, kRateEnd = 1e-5f;
// How strongly a row is pulled back to its start. The tongue moves little between people, and the wide-open mouth with the
// tongue is the easiest thing to learn wrong.
constexpr float kPull = 3e-3f, kPullTongueOut = 1e-2f, kPullNew = 3e-4f;
constexpr float kNewBias = -3.0f;
constexpr float kSeed = 0.3f;   // Adapted values are careful, so full strength can be lower than for other models.

class OnnxFeatures : public IFaceFeatures {
public:
    bool load(const std::string &onnx, int threads, std::string *error) {
        runner_.set_threads(threads);
        if (!runner_.load(onnx)) {
            *error = runner_.error();
            return false;
        }
        const auto in = runner_.inputs(), out = runner_.outputs();
        for (size_t i = 0; i < out.size(); i++) {
            buf_.emplace_back(out[i].elements());
            if (out[i].name == face::kFeatureOutput)
                index_ = i;
        }
        if (in.size() != 1 || in[0].dtype != DType::F32 || in[0].shape.size() != 4 || in[0].shape[1] != 1 ||
            index_ >= out.size() || std::any_of(out.begin(), out.end(), [](const TensorSpec &s) { return s.dtype != DType::F32; })) {
            *error = "the face model does not give features";
            return false;
        }
        h_ = uint32_t(in[0].shape[2]);
        w_ = uint32_t(in[0].shape[3]);
        small_.resize(size_t(w_) * h_);
        input_.resize(small_.size());
        std::error_code ec;
        id_ = std::filesystem::file_size(onnx, ec);
        return true;
    }
    size_t size() const override { return buf_[index_].size(); }
    uint64_t id() const override { return id_; }
    bool run(const uint8_t *image, uint32_t w, uint32_t h, float *features) override {
        img::resize_linear({image, w, h, w}, img::Mut{small_.data(), w_, h_, w_});
        for (size_t i = 0; i < small_.size(); i++)
            input_[i] = float(small_[i]) / 255.0f;
        const auto in = runner_.inputs(), out = runner_.outputs();
        TensorView iv[] = {{input_.data(), &in[0]}};
        std::vector<TensorView> ov(out.size());
        for (size_t i = 0; i < out.size(); i++)
            ov[i] = {buf_[i].data(), &out[i]};
        if (!runner_.run(iv, ov))
            return false;
        std::copy(buf_[index_].begin(), buf_[index_].end(), features);
        return true;
    }

private:
    OnnxRunner runner_;
    size_t index_ = SIZE_MAX;
    uint64_t id_ = 0;
    uint32_t w_ = 0, h_ = 0;
    std::vector<uint8_t> small_;
    std::vector<float> input_;
    std::vector<std::vector<float>> buf_;
};

// Adam for one block of weights.
struct Adam {
    std::vector<float> m, v;
    explicit Adam(size_t n) : m(n, 0.0f), v(n, 0.0f) {}
    void step(std::vector<float> &x, const std::vector<float> &g, float rate, int t) {
        const float c1 = 1.0f - std::pow(0.9f, float(t)), c2 = 1.0f - std::pow(0.999f, float(t));
        const float a = rate / c1, d = 1.0f / c2;
        for (size_t i = 0; i < x.size(); i++) {
            m[i] = 0.9f * m[i] + 0.1f * g[i];
            v[i] = 0.999f * v[i] + 0.001f * g[i] * g[i];
            x[i] -= a * m[i] / (std::sqrt(v[i] * d) + 1e-8f);
        }
    }
};

}

std::unique_ptr<IFaceFeatures> load_face_features(const std::string &onnx, int threads, std::string *error) {
    auto f = std::make_unique<OnnxFeatures>();
    std::string err;
    if (!f->load(onnx, threads, &err)) {
        if (error)
            *error = err;
        return nullptr;
    }
    return f;
}

bool read_take(const std::filesystem::path &bin, IFaceFeatures &model, const std::function<bool()> &go_on, TakeData *out) {
    constexpr size_t kEvery = 3;
    const size_t F = model.size();
    *out = {};
    out->features = F;
    std::ifstream f(bin, std::ios::binary);
    char magic[8];
    uint32_t wh[2], counts[2] = {uint32_t(kShapeCount), uint32_t(kShapeCount)};
    const auto read = [&f](void *p, size_t n) { return bool(f.read(static_cast<char *>(p), std::streamsize(n))); };
    if (!read(magic, 8) || memcmp(magic, "BBLTRN0", 7) != 0 || !read(wh, 8) || (magic[7] == '2' && !read(counts, 8)) ||
        !wh[0] || !wh[1] || wh[0] > 1024 || wh[1] > 1024 || counts[0] < kShapeCount || counts[0] > 1024 ||
        counts[1] != kShapeCount)
        return false;
    const size_t img = size_t(wh[0]) * wh[1], record = 8 + (counts[0] + counts[1]) * 4 + img;
    const std::streamoff start = f.tellg();
    std::error_code ec;
    const uint64_t bytes = std::filesystem::file_size(bin, ec);
    if (ec || bytes < uint64_t(start) + record)
        return false;
    const size_t records = size_t((bytes - uint64_t(start)) / record), n = (records + kEvery - 1) / kEvery;

    // The kept features: the header names the model and the take, by its size and the time of its first frame.
    uint64_t first = 0;
    if (!read(&first, 8))
        return false;
    const std::filesystem::path keep = std::filesystem::path(bin).replace_extension(".feat");
    const uint64_t head[6] = {0x3154414546424c42ull, model.id(), F, n, bytes, first};
    out->x.resize(n * F);
    bool kept = false;
    {
        std::ifstream k(keep, std::ios::binary);
        uint64_t have[6] = {};
        kept = k.read(reinterpret_cast<char *>(have), sizeof(have)) && memcmp(have, head, sizeof(head)) == 0 &&
               k.read(reinterpret_cast<char *>(out->x.data()), std::streamsize(out->x.size() * 4));
    }
    std::vector<uint8_t> image(img);
    std::vector<float> labels(counts[0]);
    out->y.assign(n * kLabelCount, 0.0f);
    out->base.resize(n * kShapeCount);
    for (size_t i = 0; i < n; i++) {
        if (go_on && !go_on())
            return false;
        f.seekg(start + std::streamoff(i * kEvery * record + 8));
        if (!read(labels.data(), labels.size() * 4) || !read(&out->base[i * kShapeCount], kShapeCount * 4))
            return false;
        float *y = &out->y[i * kLabelCount];
        std::copy_n(labels.begin(), std::min(labels.size(), size_t(kLabelCount)), y);
        // Takes of older runtimes have no labels for the extra shapes, which follow their coarser shape then.
        for (size_t e = 0; labels.size() < kLabelCount && e < face::kExtraShapes.size(); e++)
            for (size_t s = 0; s < kShapeCount; s++)
                if (std::string_view(face::kExtraShapes[e].base) == face::kShapes[s])
                    y[kShapeCount + e] = y[s];
        if (!kept && (!read(image.data(), img) || !model.run(image.data(), wh[0], wh[1], &out->x[i * F])))
            return false;
    }
    if (!kept) {   // Without them, the next time only takes longer.
        const std::filesystem::path tmp = keep.string() + ".tmp";
        std::ofstream k(tmp, std::ios::binary | std::ios::trunc);
        k.write(reinterpret_cast<const char *>(head), sizeof(head));
        k.write(reinterpret_cast<const char *>(out->x.data()), std::streamsize(out->x.size() * 4));
        k.close();
        if (k)
            std::filesystem::rename(tmp, keep, ec);
        if (!k || ec)
            std::filesystem::remove(tmp, ec);
    }
    out->size = n;
    return true;
}

TakeScore score_take(const Step &step, const TakeData &take, const face::FaceHead &head, bool builtin) {
    // The correlation of two series, 0 if one of them hardly moves. *moves: whether x varies by more than a tenth.
    const auto correlation = [&](const auto &x_at, const auto &y_at, bool *moves = nullptr) {
        double n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        for (size_t i = 0; i < take.size; i++) {
            const double x = x_at(i), y = y_at(i);
            if (!std::isfinite(x))
                continue;
            n++, sx += x, sy += y, sxx += x * x, syy += y * y, sxy += x * y;
        }
        const double vx = n * sxx - sx * sx, vy = n * syy - sy * sy;
        if (moves)
            *moves = n > 0 && vx > 0.01 * n * n && vy > 1e-12;
        return n > 0 && vx > 1e-12 && vy > 1e-12 ? (n * sxy - sx * sy) / std::sqrt(vx * vy) : 0.0;
    };
    const size_t K = head.outputs.size();
    std::vector<float> out(take.size * K);
    for (size_t i = 0; i < take.size; i++)
        head.apply(&take.x[i * take.features], &out[i * K]);
    // The output of the head for each shape, SIZE_MAX if the model never learned it.
    std::vector<size_t> col(kShapeCount, SIZE_MAX);
    for (size_t s = 0; s < kShapeCount; s++)
        for (size_t k = 0; k < K; k++)
            if (head.outputs[k] == face::kShapes[s])
                for (size_t r = 0; r < head.rows; r++)
                    if (head.p[r * K + k] != 0)
                        col[s] = k;

    TakeScore sc;
    double sum_new = 0, sum_old = 0;
    size_t judged = 0;
    const auto target = [&](const std::string &shape) {
        const auto it = step.targets.find(shape);
        return it == step.targets.end() ? 0.0f : it->second;
    };
    bool any = false;
    for (size_t s = 0; s < kShapeCount; s++) {
        any |= target(face::kShapes[s]) != 0;
        if (target(face::kShapes[s]) == 0 || col[s] == SIZE_MAX)
            continue;
        const auto y = [&](size_t i) { return take.y[i * kLabelCount + s]; };
        judged++;
        sum_new += std::clamp(correlation([&](size_t i) { return out[i * K + col[s]]; }, y), 0.0, 1.0);
        sum_old += std::clamp(correlation([&](size_t i) { return take.base[i * kShapeCount + s]; }, y), 0.0, 1.0);
    }
    for (const auto &[shape, v] : step.targets)
        any |= v != 0;
    if (!any) {   // Neutral: nothing to follow.
        sc.judged = true;
        sc.quality = 1;
        return sc;
    }
    if (!judged)
        return sc;
    sc.judged = true;
    sc.quality = float(std::max(sum_new, sum_old) / double(judged));

    // Left minus right of each pair that the take moves to one side.
    for (size_t l = 0; l < kShapeCount; l++) {
        const std::string left = face::kShapes[l];
        if (!left.ends_with("Left"))
            continue;
        const std::string right = left.substr(0, left.size() - 4) + "Right";
        const size_t r = size_t(std::find(face::kShapes.begin(), face::kShapes.end(), right) - face::kShapes.begin());
        const float a = target(left), b = target(right);
        if (r >= kShapeCount || (a == b && (a == 0 || step.path.rfind("dot", 0) != 0)))
            continue;
        const auto y = [&](size_t i) { return double(take.y[i * kLabelCount + l]) - take.y[i * kLabelCount + r]; };
        bool moves_new = false, moves_old = false;
        double c_new = 0, c_old = 0;
        if (col[l] != SIZE_MAX && col[r] != SIZE_MAX)
            c_new = correlation([&](size_t i) { return double(out[i * K + col[l]]) - out[i * K + col[r]]; }, y, &moves_new);
        if (builtin)
            c_old = correlation([&](size_t i) { return double(take.base[i * kShapeCount + l]) - take.base[i * kShapeCount + r]; },
                                y, &moves_old);
        const bool wrong_new = moves_new && c_new < -0.5, wrong_old = moves_old && c_old < -0.5;
        const bool right_new = moves_new && c_new > 0.5, right_old = moves_old && c_old > 0.5;
        sc.other_side |= (wrong_new && !right_old) || (wrong_old && !right_new);
    }
    return sc;
}

std::optional<face::FaceHead> adapt_head(const face::FaceHead &base, const AdaptData &data,
                                         const std::function<bool(float)> &progress) {
    const size_t F = data.features, S = data.shapes.size(), n = data.size(), K0 = base.outputs.size();
    if (!n || F != base.features || data.y.size() != n * S)
        return std::nullopt;
    // The shapes that the takes cover, and the rows: the model's own ones, then one for each shape it cannot give.
    std::vector<size_t> cover;
    for (size_t s = 0; s < S; s++)
        for (size_t i = 0; i < n; i++)
            if (data.y[i * S + s] > 0.9f) {
                cover.push_back(s);
                break;
            }
    if (cover.empty())
        return std::nullopt;
    const size_t C = cover.size();   // The outputs that learn: the first C ones.
    const auto given = [&](size_t o) {
        for (size_t r = 0; r < base.rows; r++)
            if (base.p[r * K0 + o] != 0)
                return true;
        return false;
    };
    std::vector<size_t> own;   // The base output of each output, SIZE_MAX = new.
    face::FaceHead h;
    size_t added = 0;
    for (size_t s : cover) {
        h.outputs.push_back(data.shapes[s]);
        const size_t o = size_t(std::find(base.outputs.begin(), base.outputs.end(), data.shapes[s]) - base.outputs.begin());
        own.push_back(o < K0 && given(o) ? o : SIZE_MAX);
        added += own.back() == SIZE_MAX;
    }
    // The model's other shapes stay as they are.
    for (size_t o = 0; o < K0; o++)
        if (given(o) && std::find(own.begin(), own.end(), o) == own.end()) {
            h.outputs.push_back(base.outputs[o]);
            own.push_back(o);
        }
    const size_t K = own.size();
    h.features = F;
    h.rows = base.rows + added;
    h.seed = kSeed;
    h.w = base.w;
    h.b = base.b;
    h.w.resize(h.rows * F, 0.0f);
    h.b.resize(h.rows, kNewBias);
    h.p.assign(h.rows * K, 0.0f);
    std::vector<float> pull(h.rows, kPull);
    std::fill(pull.begin() + long(base.rows), pull.end(), kPullNew);
    for (size_t k = 0, next = base.rows; k < K; k++) {
        if (own[k] == SIZE_MAX) {
            h.p[next++ * K + k] = 1.0f;
            continue;
        }
        for (size_t r = 0; r < base.rows; r++) {
            h.p[r * K + k] = base.p[r * K0 + own[k]];
            if (h.p[r * K + k] != 0 && h.outputs[k] == "tongueOut")
                pull[r] = kPullTongueOut;
        }
    }
    const std::vector<float> w0 = h.w, b0 = h.b;

    // Minimizes the mean squared error over the shapes + the pull, on random batches.
    std::mt19937 rng(1);
    std::uniform_int_distribution<size_t> pick(0, n - 1);
    Adam aw(h.w.size()), ab(h.b.size());
    std::vector<float> gw(h.w.size()), gb(h.b.size()), y(h.rows), out(K);
    int t = 0;
    for (int e = 0; e < kEpochs; e++) {
        const float rate = kRate * (1.0f - float(e) / float(kEpochs)) + kRateEnd;
        for (int done = 0; done < kEpochSamples; done += kBatch) {
            const int batch = std::min(kBatch, kEpochSamples - done);
            for (size_t r = 0; r < h.rows; r++) {
                const float c = 2.0f * pull[r] / float(C);
                for (size_t f = r * F; f < (r + 1) * F; f++)
                    gw[f] = c * (h.w[f] - w0[f]);
                gb[r] = c * (h.b[r] - b0[r]);
            }
            const float scale = 2.0f / float(size_t(batch) * C);
            for (int s = 0; s < batch; s++) {
                const size_t i = pick(rng);
                const float *x = &data.x[i * F], *label = &data.y[i * S];
                std::fill(out.begin(), out.end(), 0.0f);
                for (size_t r = 0; r < h.rows; r++) {
                    const float *row = &h.w[r * F];
                    float sum[8] = {}, z = h.b[r];
                    size_t f = 0;
                    for (; f + 8 <= F; f += 8)
                        for (size_t q = 0; q < 8; q++)
                            sum[q] += row[f + q] * x[f + q];
                    for (; f < F; f++)
                        z += row[f] * x[f];
                    for (float q : sum)
                        z += q;
                    y[r] = 1.0f / (1.0f + std::exp(-z));
                    for (size_t k = 0; k < C; k++)
                        out[k] += h.p[r * K + k] * y[r];
                }
                for (size_t k = 0; k < C; k++)
                    out[k] = data.known(i, cover[k]) ? scale * (out[k] - label[cover[k]]) : 0.0f;
                for (size_t r = 0; r < h.rows; r++) {
                    float g = 0;
                    for (size_t k = 0; k < C; k++)
                        g += h.p[r * K + k] * out[k];
                    g *= y[r] * (1.0f - y[r]);
                    if (g == 0)
                        continue;
                    float *grow = &gw[r * F];
                    for (size_t f = 0; f < F; f++)
                        grow[f] += g * x[f];
                    gb[r] += g;
                }
            }
            t++;
            aw.step(h.w, gw, rate, t);
            ab.step(h.b, gb, rate, t);
        }
        if (progress && !progress(float(e + 1) / float(kEpochs)))
            return std::nullopt;
    }
    return h;
}

float head_error(const face::FaceHead &head, const AdaptData &data) {
    const size_t S = data.shapes.size(), K = head.outputs.size(), n = data.size();
    std::vector<std::pair<size_t, size_t>> pairs;   // Output, label.
    for (size_t k = 0; k < K; k++)
        for (size_t s = 0; s < S; s++)
            for (size_t i = 0; data.shapes[s] == head.outputs[k] && i < n; i++)
                if (data.y[i * S + s] > 0.9f) {
                    pairs.emplace_back(k, s);
                    break;
                }
    if (pairs.empty() || head.features != data.features)
        return 0;
    double sum = 0;
    size_t count = 0;
    std::vector<float> out(K);
    for (size_t i = 0; i < n; i++) {
        head.apply(&data.x[i * data.features], out.data());
        for (const auto &[k, s] : pairs)
            if (data.known(i, s)) {
                sum += std::fabs(out[k] - data.y[i * S + s]);
                count++;
            }
    }
    return count ? float(sum / double(count)) : 0.0f;
}

}

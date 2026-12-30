// "Adapt to my face": the layer file, its training, the quality of takes, and the whole way through the trainer with a
// made-up face model.

#include <doctest/doctest.h>

#include "model/face_head.h"
#include "model/face_shapes.h"
#include "state/expression_state.h"
#include "train/face_adapt.h"
#include "train/trainer.h"

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>

using namespace babble;
using json = nlohmann::json;
using doctest::Approx;
namespace fs = std::filesystem;

namespace {

size_t shape(const std::string &name) {
    return size_t(std::find(face::kShapes.begin(), face::kShapes.end(), name) - face::kShapes.begin());
}

// Each shape has 16 features that follow it, as a real model spreads what it sees over many features. The layer reads each
// shape from its own ones, except the special tongue shapes, which it does not know, like the real one.
constexpr size_t kEach = 16, kFeatures = train::kShapeCount * kEach;
std::vector<float> spread(const std::vector<float> &shapes) {
    std::vector<float> f(kFeatures);
    for (size_t i = 0; i < kFeatures; i++)
        f[i] = shapes[i / kEach];
    return f;
}
face::FaceHead fake_head(float gain = 6) {
    face::FaceHead h;
    h.features = kFeatures;
    h.rows = train::kShapeCount;
    h.outputs.assign(face::kShapes.begin(), face::kShapes.end());
    h.w.assign(h.rows * h.features, 0.0f);
    h.b.assign(h.rows, -3.0f);
    h.p.assign(h.rows * h.rows, 0.0f);
    for (size_t i = 0; i < h.rows; i++) {
        std::fill_n(&h.w[i * kFeatures + i * kEach], kEach, gain / kEach);
        h.p[i * h.rows + i] = i < shape("tongueRoll") ? 1.0f : 0.0f;
    }
    return h;
}

// Reads the shapes from the image: pixel i is shape i.
struct FakeModel : train::IFaceFeatures {
    std::atomic<int> *runs;
    explicit FakeModel(std::atomic<int> *r) : runs(r) {}
    size_t size() const override { return kFeatures; }
    uint64_t id() const override { return 7; }
    bool run(const uint8_t *image, uint32_t, uint32_t, float *f) override {
        ++*runs;
        for (size_t i = 0; i < kFeatures; i++)
            f[i] = float(image[i / kEach]) / 255.0f;
        return true;
    }
};

fs::path temp_dir(const char *tag) {
    const fs::path p = fs::temp_directory_path() / (std::string("babble-adapt-") + tag + "-" + std::to_string(getpid()));
    fs::remove_all(p);
    fs::create_directories(p);
    return p;
}

// A take of a step of the default routine. The face reaches `reach` of the expression (in the image), and the built-in model
// sees `base` of it. `swap` moves the face to the other side.
void write_take(const fs::path &set, const std::string &id, float reach, float base, bool swap = false, bool base_swap = false) {
    const train::Routine r = train::default_routine();
    const train::Step s = *std::find_if(r.steps.begin(), r.steps.end(), [&](const auto &x) { return x.id == id; });
    const auto other = [](size_t i) {
        std::string n = face::kShapes[i];
        for (const auto &[a, b] : {std::pair<std::string, std::string>{"Left", "Right"}, {"Right", "Left"}})
            if (n.ends_with(a))
                return shape(n.substr(0, n.size() - a.size()) + b);
        return i;
    };
    std::ofstream f(set / ("step_" + id + ".bin"), std::ios::binary);
    const uint32_t head[4] = {16, 16, uint32_t(train::kLabelCount), uint32_t(train::kShapeCount)};
    f.write("BBLTRN02", 8);
    f.write(reinterpret_cast<const char *>(head), 16);
    const int n = 240;
    static uint64_t clock = 0;
    clock += 1'000'000;
    for (int k = 0; k < n; k++) {
        const double t = r.step_duration(s) * k / n;
        float y[train::kLabelCount], b[train::kShapeCount];
        train::step_values(r, s, t, y);
        std::vector<uint8_t> image(256, 0);
        for (size_t i = 0; i < train::kShapeCount; i++) {
            image[i] = uint8_t(255 * reach * y[swap ? other(i) : i]);
            b[i] = base * y[base_swap ? other(i) : i];
        }
        const uint64_t ns = clock + uint64_t(k);
        f.write(reinterpret_cast<const char *>(&ns), 8);
        f.write(reinterpret_cast<const char *>(y), sizeof(y));
        f.write(reinterpret_cast<const char *>(b), sizeof(b));
        f.write(reinterpret_cast<const char *>(image.data()), 256);
    }
    std::ofstream(set / ("step_" + id + ".json"))
        << json{{"id", id}, {"samples", n}, {"recorded_at", 5.0}, {"base_model", "builtin:x"}, {"quality", 0.1}};
}

train::StepStatus step_of(const train::Trainer &t, const std::string &id) {
    for (const auto &s : t.status().steps)
        if (s.id == id)
            return s;
    return {};
}

bool wait_for(const std::function<bool()> &done, int max_ms = 60000) {
    for (int i = 0; i < max_ms / 5; i++) {
        if (done())
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
}

}

TEST_CASE("face layer: apply, save, load, and bad files") {
    const fs::path dir = temp_dir("file");
    const face::FaceHead h = fake_head();
    std::vector<float> in(train::kShapeCount, 0.0f), out(h.outputs.size());
    in[shape("jawOpen")] = 1;
    in[shape("tongueRoll")] = 1;
    h.apply(spread(in).data(), out.data());
    CHECK(out[shape("jawOpen")] == Approx(1 / (1 + std::exp(-3.0))));
    CHECK(out[shape("jawLeft")] == Approx(1 / (1 + std::exp(3.0))));
    CHECK(out[shape("tongueRoll")] == 0);

    REQUIRE(h.save(dir / "a.head"));
    std::string err;
    const auto back = face::FaceHead::load(dir / "a.head", &err);
    REQUIRE_MESSAGE(back, err);
    CHECK(back->w == h.w);
    CHECK(back->b == h.b);
    CHECK(back->p == h.p);
    CHECK(back->outputs == h.outputs);
    CHECK(back->seed == h.seed);
    fs::resize_file(dir / "a.head", fs::file_size(dir / "a.head") - 4);
    CHECK_FALSE(face::FaceHead::load(dir / "a.head", &err));
    CHECK(err.find("cut off") != std::string::npos);
    std::ofstream(dir / "b.head") << "something else entirely";
    CHECK_FALSE(face::FaceHead::load(dir / "b.head", &err));
    CHECK_FALSE(face::FaceHead::load(dir / "none.head", &err));

    // The shipped one fits the shipped model.
    const auto shipped = face::FaceHead::load(fs::path(BABBLE_RESOURCES_DIR) / "models" / "face_vit_240.head", &err);
    REQUIRE_MESSAGE(shipped, err);
    CHECK(shipped->features == 768);
    CHECK(shipped->outputs == std::vector<std::string>(face::kShapes.begin(), face::kShapes.end()));
    fs::remove_all(dir);
}

TEST_CASE("adapting: weak expressions reach full strength, new shapes are learned, the others stay") {
    const face::FaceHead base = fake_head();
    train::AdaptData d;
    d.features = kFeatures;
    d.shapes.assign(face::kShapes.begin(), face::kShapes.end());
    d.shapes.push_back("jawClench");
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(0, 1);
    const size_t S = d.shapes.size(), smile = shape("mouthSmileLeft"), roll = shape("tongueRoll"), clench = S - 1;
    for (int i = 0; i < 900; i++) {
        // This face moves a smile only half as far as the model expects; clenching shows as a bit of two other features.
        const float v = float(i % 10) / 9, noise = 0.02f * u(rng);
        std::vector<float> x(train::kShapeCount, noise), y(S, 0.0f);
        if (i % 3 == 0)
            x[smile] = 0.5f * v, y[smile] = v;
        else if (i % 3 == 1)
            x[roll] = v, y[roll] = v;
        else
            x[shape("cheekPuffLeft")] = x[shape("cheekPuffRight")] = 0.4f * v, y[clench] = v;
        const auto f = spread(x);
        d.x.insert(d.x.end(), f.begin(), f.end());
        d.y.insert(d.y.end(), y.begin(), y.end());
    }
    float last = 0;
    const auto h = train::adapt_head(base, d, [&](float p) {
        CHECK(p >= last);
        last = p;
        return true;
    });
    REQUIRE(h);
    CHECK(last == Approx(1.0f));
    CHECK(train::head_error(*h, d) < 0.5f * train::head_error(base, d));
    const auto at = [&](const face::FaceHead &head, const std::string &name, std::vector<float> x) {
        std::vector<float> out(head.outputs.size());
        head.apply(spread(x).data(), out.data());
        const auto it = std::find(head.outputs.begin(), head.outputs.end(), name);
        REQUIRE(it != head.outputs.end());
        return out[size_t(it - head.outputs.begin())];
    };
    std::vector<float> rest(train::kShapeCount, 0.0f), half = rest, tongue = rest, teeth = rest, jaw = rest;
    half[smile] = 0.5f;
    tongue[roll] = 1;
    teeth[shape("cheekPuffLeft")] = teeth[shape("cheekPuffRight")] = 0.4f;
    jaw[shape("jawOpen")] = 1;
    CHECK(at(*h, "mouthSmileLeft", half) > at(base, "mouthSmileLeft", half) + 0.2f);
    CHECK(at(*h, "mouthSmileLeft", rest) < 0.15f);
    CHECK(at(*h, "tongueRoll", tongue) > 0.6f);
    CHECK(at(*h, "tongueRoll", rest) < 0.15f);
    CHECK(at(*h, "jawClench", teeth) > 0.4f);
    // Nothing was recorded for the jaw: it works as before. A shape that nobody knows is not there.
    CHECK(at(*h, "jawOpen", jaw) == Approx(at(base, "jawOpen", jaw)));
    CHECK(std::find(h->outputs.begin(), h->outputs.end(), "tongueFlat") == h->outputs.end());

    CHECK_FALSE(train::adapt_head(base, d, [](float) { return false; }));   // Cancelled.
    std::fill(d.y.begin(), d.y.end(), 0.0f);
    CHECK_FALSE(train::adapt_head(base, d));   // Only a relaxed face.
}

TEST_CASE("adapting: talking teaches that the tongue is in, and nothing about the other shapes") {
    const face::FaceHead base = fake_head();
    const size_t out = shape("tongueOut"), jaw = shape("jawOpen");
    const auto make = [&](bool talk) {
        train::AdaptData d;
        d.features = kFeatures;
        d.shapes.assign(face::kShapes.begin(), face::kShapes.end());
        const size_t S = d.shapes.size();
        for (int i = 0; i < 900; i++) {
            const float v = float(i % 10) / 9;
            std::vector<float> x(train::kShapeCount, 0.0f), y(S, 0.0f);
            if (i % 3 == 0)
                x[out] = v, y[out] = v;
            else if (i % 3 == 1)
                x[jaw] = v, y[jaw] = v;
            else   // The tongue shows, between funnelled lips. The labels are all 0, though the jaw moves.
                x[jaw] = v, x[out] = 0.8f * v, x[shape("mouthFunnel")] = v;
            if (i % 3 == 2 && !talk)
                continue;
            const auto f = spread(x);
            d.x.insert(d.x.end(), f.begin(), f.end());
            d.y.insert(d.y.end(), y.begin(), y.end());
            d.tongue_only.push_back(i % 3 == 2);
        }
        return d;
    };
    const auto at = [&](const face::FaceHead &h, const std::vector<float> &x, const char *name) {
        std::vector<float> o(h.outputs.size());
        h.apply(spread(x).data(), o.data());
        return o[size_t(std::find(h.outputs.begin(), h.outputs.end(), name) - h.outputs.begin())];
    };
    std::vector<float> speech(train::kShapeCount, 0.0f), tongue = speech;
    speech[jaw] = speech[shape("mouthFunnel")] = 1, speech[out] = 0.8f;
    tongue[out] = 1;
    const auto without = train::adapt_head(base, make(false)), with = train::adapt_head(base, make(true));
    REQUIRE(without);
    REQUIRE(with);
    CHECK(at(*without, speech, "tongueOut") > 0.4f);
    CHECK(at(*with, speech, "tongueOut") < 0.2f);
    CHECK(at(*with, tongue, "tongueOut") > 0.8f);
    CHECK(at(*with, speech, "jawOpen") > 0.8f);
    CHECK(train::head_error(*with, make(true)) < 0.1f);
}

TEST_CASE("training: takes are checked with both models, and adapting makes a model for the library") {
    const fs::path data = temp_dir("train");
    std::atomic<int> runs{0};
    train::TrainerDeps deps;
    deps.data_dir = data;
    deps.models_dir = data / "installed";
    deps.face_head = data / "own.head";
    deps.speak = false;
    std::string base_model = "builtin:x";
    deps.base_model = [&] { return base_model; };
    REQUIRE(fake_head().save(deps.face_head));
    {   // Without a face model, nothing changes for the takes, and adapting is not available.
        train::Trainer t(deps);
        REQUIRE(t.open_set(""));
        CHECK_FALSE(t.status().adapt_available);
        std::string err;
        CHECK_FALSE(t.adapt(&err));
        CHECK_FALSE(err.empty());
    }
    const fs::path set = data / "training" / "sets" / "default";
    write_take(set, "neutral", 0, 0);
    write_take(set, "smile", 0.5f, 0);          // The built-in model misses it.
    write_take(set, "roll_upper", 0, 0.8f);     // The new model misses it.
    write_take(set, "press", 0, 0);             // Both do.
    write_take(set, "tongue_left", 0.8f, 0.1f, true);          // To the wrong side.
    write_take(set, "jaw_right", 0.8f, 0.8f, true, true);      // The same, and the built-in model agrees.
    write_take(set, "jaw_left", 0.8f, 0.8f, true, false);      // The models disagree: not reported.
    write_take(set, "jaw_clench", 0.8f, 0.8f);  // No model knows it.
    deps.face_features = [&](std::string *) { return std::make_unique<FakeModel>(&runs); };
    std::string id;
    {
        train::Trainer t(deps);
        REQUIRE(t.open_set(""));
        REQUIRE(wait_for([&] {
            const auto s = t.status().steps;
            return std::none_of(s.begin(), s.end(), [](const auto &x) { return x.checking; });
        }));
        CHECK(step_of(t, "neutral").quality == 1.0f);
        CHECK(step_of(t, "smile").quality > 0.9f);
        CHECK(step_of(t, "roll_upper").quality > 0.9f);
        CHECK(step_of(t, "press").judged);
        CHECK(step_of(t, "press").quality < 0.1f);
        CHECK(step_of(t, "tongue_left").other_side);
        CHECK(step_of(t, "jaw_right").other_side);
        CHECK_FALSE(step_of(t, "jaw_left").other_side);
        CHECK_FALSE(step_of(t, "smile").other_side);
        CHECK_FALSE(step_of(t, "jaw_clench").judged);
        const int once = runs;
        CHECK(once == 8 * 80);

        std::string err;
        REQUIRE_MESSAGE(t.adapt(&err), err);
        CHECK_FALSE(t.adapt(&err));             // Already running.
        CHECK_FALSE(t.record({"smile"}, &err));
        REQUIRE(wait_for([&] { return !t.status().adapt_running; }));
        CHECK(runs == once);                    // The features were kept.
        id = t.take_adapted();
        REQUIRE_MESSAGE(!id.empty(), t.status().message);
        CHECK(t.take_adapted().empty());
        CHECK(t.status().message.find("other side") != std::string::npos);
        CHECK(t.latest_model("adapted") == id);
        const auto m = t.model(id);
        REQUIRE(m);
        CHECK(m->kind == "adapted");
        CHECK(m->steps.size() == 6);            // Without the two to the wrong side.
        CHECK(m->error_after < m->error_before);
        const auto file = t.install_model(id, &err);
        REQUIRE_MESSAGE(file, err);
        CHECK(*file == "adapted-" + id + ".head");
        CHECK(face::FaceHead::load(deps.models_dir / *file));
        base_model = "adapted:" + *file;
        t.tick(0);
        CHECK(t.status().active_adapted == id);
        CHECK(t.model(id)->active);

        // Cancelling leaves no model behind.
        REQUIRE(t.adapt());
        t.cancel_adapt();
        REQUIRE(wait_for([&] { return !t.status().adapt_running; }));
        CHECK(t.take_adapted().empty());
        CHECK(t.models().size() == 1);
        CHECK(t.forget("press"));
        CHECK_FALSE(fs::exists(set / "step_press.feat"));
    }
    {   // The results are kept with the takes. A new take is looked at again.
        write_take(set, "smile", 0, 0);
        const int before = runs;
        train::Trainer t(deps);
        REQUIRE(t.open_set(""));
        REQUIRE(wait_for([&] { return !step_of(t, "smile").checking; }));
        CHECK(step_of(t, "smile").quality < 0.1f);
        CHECK(step_of(t, "tongue_left").other_side);
        CHECK(step_of(t, "roll_upper").quality > 0.9f);
        CHECK(runs == before + 80);   // Only the new take ran through the model.
        CHECK(t.delete_model(id));
        CHECK(t.status().adapted_model.empty());
        CHECK_FALSE(fs::exists(deps.models_dir / ("adapted-" + id + ".head")));
    }
    {   // A broken take or model does not stop the runtime or loop.
        std::ofstream(set / "step_pucker.bin") << "broken";
        std::ofstream(set / "step_pucker.json") << json{{"samples", 5}, {"recorded_at", 9.0}};
        train::Trainer t(deps);
        REQUIRE(t.open_set(""));
        REQUIRE(wait_for([&] { return !step_of(t, "pucker").checking; }));
        deps.face_features = [](std::string *e) { *e = "no such file"; return std::unique_ptr<train::IFaceFeatures>(); };
        fs::remove(set / "step_smile.json");
        write_take(set, "smile", 1, 1);
        train::Trainer broken(deps);
        REQUIRE(broken.open_set(""));
        REQUIRE(wait_for([&] { return !broken.status().adapt_available; }));
        CHECK(broken.status().adapt_unavailable == "no such file");
        CHECK_FALSE(step_of(broken, "smile").checking);
    }
    fs::remove_all(data);
}

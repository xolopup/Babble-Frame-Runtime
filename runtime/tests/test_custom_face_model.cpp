// The face pipeline with a custom model: an ONNX model written by onnx_test_model.h, with a description next to it.
// Skipped where ONNX Runtime is not available.

#include <doctest/doctest.h>

#include "core/clock.h"
#include "core/metrics.h"
#include "model/babble_mono_face.h"
#include "model/face_head.h"
#include "model/onnx_runner.h"
#include "remap/remap.h"
#include "state/expression_state.h"

#include "onnx_test_model.h"

#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <thread>

using namespace babble;
using json = nlohmann::json;
using doctest::Approx;

TEST_CASE("the face pipeline runs a custom ONNX model and switches models live") {
    if (!OnnxRunner::available())
        return;
    const auto dir = std::filesystem::temp_directory_path() / ("babble-custom-face-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    {
        std::ofstream(dir / "mean.onnx", std::ios::binary) << babble_test::mean_model(32, 1);
        // Raw pixels (scale 1); the first value is jawOpen, the second a new signal, the third is dropped.
        std::ofstream(dir / "mean.json") << json{{"input", {{"scale", 1.0}}}, {"outputs", {"jawOpen", "customA", ""}}};
        std::ofstream(dir / "broken.onnx") << "not a model";
    }

    const json threads = json::object();
    ExpressionState state;
    StatsRegistry stats;
    LatestSlot<StereoFrame> slot;
    auto make = [&](json cfg) {
        cfg["from"] = "face";
        cfg["model"] = "face_mono_224_fp16.pte";
        cfg["one_euro"] = false;
        cfg["calibration"] = {{"mode", "raw"}};
        PipelineDeps deps{"face", threads, [&](const std::string &s) { return s == "face" ? &slot : nullptr; }, state,
                          stats, {}, BABBLE_MODELS_DIR};
        auto p = std::make_unique<BabbleMonoFace>(cfg, std::move(deps));
        REQUIRE(p->init());
        return p;
    };

    auto p = make({{"model_source", "custom"}, {"custom_model", (dir / "mean.onnx").string()}});
    json info = p->info();
    CHECK(info["active"] == "custom");
    CHECK(info["backend"] == "onnx");
    CHECK(info["model"] == "mean.onnx");
    CHECK(info["input"] == json{1, 1, 32, 32});
    CHECK(info["outputs"] == 3);
    CHECK(info["signals"] == 2);
    CHECK(info["error"] == "");
    // The new output name is a signal now, so remap and the OSC router can use it.
    CHECK(state.snapshot().names.end() != std::find(state.snapshot().names.begin(), state.snapshot().names.end(), "customA"));

    // The input is the 32x32 image in raw pixel values (scale 1).
    std::vector<uint8_t> px(64 * 64, 100);
    Frame f;
    f.width = f.height = f.stride = 64;
    f.data = px.data();
    f.size = px.size();
    std::vector<float> in(32 * 32);
    p->prepare(f, in.data());
    CHECK(in[0] == Approx(100.0f));
    CHECK(in[32 * 32 - 1] == Approx(100.0f));

    // Live options: a bad value is refused; a good one waits for the pipeline thread.
    CHECK_FALSE(p->set_option("model_source", "bogus"));
    CHECK_FALSE(p->set_option("custom_model", 5));
    CHECK(p->set_option("model_source", "builtin"));
    CHECK(p->info()["pending"] == true);
    CHECK(p->info()["model_source"] == "builtin");

    // A custom model that cannot load falls back to the built-in model, with the error in the status.
    auto broken = make({{"model_source", "custom"}, {"custom_model", (dir / "broken.onnx").string()}});
    info = broken->info();
    CHECK(info["active"] == "builtin");
    CHECK(info["backend"] == "executorch");
    CHECK_FALSE(info["error"].get<std::string>().empty());
    auto missing = make({{"model_source", "custom"}, {"custom_model", "nope.onnx"}});
    CHECK(missing->info()["active"] == "builtin");
    CHECK(missing->info()["error"].get<std::string>().find("does not exist") != std::string::npos);

    // The built-in model keeps the Baballonia contract.
    auto builtin = make(json::object());
    CHECK(builtin->info()["active"] == "builtin");
    CHECK(builtin->info()["input"] == json{1, 1, 224, 224});
    CHECK(builtin->info()["outputs"] == 45);

    // An add-on runs beside it, with its own signals; a shape that the built-in model lacks becomes a signal too.
    const auto has = [&](const std::string &n) {
        const auto snap = state.snapshot();
        return std::find(snap.names.begin(), snap.names.end(), n) != snap.names.end();
    };
    std::ofstream(dir / "addon.onnx", std::ios::binary) << babble_test::mean_model(32, 1);
    std::ofstream(dir / "addon.json") << json{{"input", {{"scale", 1.0}}}, {"outputs", {"jawOpen", "jawClench", ""}}};
    CHECK_FALSE(has("jawClench"));
    auto both = make({{"addon_model", (dir / "addon.onnx").string()}});
    info = both->info();
    CHECK(info["active"] == "builtin");
    CHECK(info["outputs"] == 45);
    CHECK(info["addon_model"] == "addon.onnx");
    CHECK(info["addon_shapes"] == json{"jawOpen", "jawClench"});
    CHECK(info["addon_error"] == "");
    CHECK(has("_addon_jawOpen"));
    CHECK(has("jawClench"));
    CHECK_FALSE(both->set_option("addon_model", 5));
    CHECK(both->set_option("addon_model", ""));
    // One that cannot load is left out, with the error in the status.
    auto bad = make({{"addon_model", (dir / "broken.onnx").string()}});
    CHECK(bad->info()["active"] == "builtin");
    CHECK(bad->info()["addon_model"] == "");
    CHECK_FALSE(bad->info()["addon_error"].get<std::string>().empty());

    // An adapted model is the shipped newer model with a last layer of its own, which can have new shapes.
    std::string err;
    auto head = face::FaceHead::load(std::filesystem::path(BABBLE_MODELS_DIR) / "face_vit_240.head", &err);
    REQUIRE_MESSAGE(head, err);
    head->outputs[38] = "jawClench";   // Was tongueRoll, which the model does not know.
    REQUIRE(head->save(dir / "mine.head"));
    const json adapted_cfg = {{"model_source", "adapted"}, {"adapted_model", "face_vit_240_int8.onnx"},
                              {"adapted_head", (dir / "mine.head").string()}, {"adapted_cpus", {0}}};
    auto adapted = make(adapted_cfg);
    info = adapted->info();
    CHECK(info["error"] == "");
    CHECK(info["active"] == "adapted");
    CHECK(info["model"] == "mine.head");
    CHECK(info["input"] == json{1, 1, 240, 240});
    CHECK(info["outputs"] == 45);
    CHECK(has("jawClench"));
    in.resize(240 * 240);
    adapted->prepare(f, in.data());
    CHECK(in[0] == Approx(100.0f / 255));
    CHECK_FALSE(adapted->set_option("adapted_head", 5));
    CHECK(adapted->set_option("model_source", "builtin"));
    CHECK(adapted->info()["model_source"] == "builtin");
    // Without a layer, or with a broken one, the built-in model runs.
    for (const char *file : {"", "broken.onnx", "none.head"}) {
        CAPTURE(file);
        json cfg = adapted_cfg;
        cfg["adapted_head"] = *file ? (dir / file).string() : "";
        auto q = make(cfg);
        CHECK(q->info()["active"] == "builtin");
        CHECK_FALSE(q->info()["error"].get<std::string>().empty());
    }
    std::filesystem::remove_all(dir);
}

// tools/check_build.sh trains an add-on model with train_face.py and passes its folder. Its reference images go through
// the running pipeline and the remap stage, which must give the values that PyTorch gave.
TEST_CASE("the face pipeline runs a trained add-on beside the built-in model") {
    const char *folder = getenv("BABBLE_TEST_ADDON");
    if (!folder)
        return;
    const std::filesystem::path dir = folder;
    const json ref = json::parse(std::ifstream(dir / "reference.json"));
    const json names = json::parse(std::ifstream(dir / "personal.json"))["outputs"];
    const uint32_t w = ref["width"], h = ref["height"];
    std::ifstream images(dir / "reference_inputs.bin", std::ios::binary);
    const std::vector<uint8_t> px((std::istreambuf_iterator<char>(images)), {});
    REQUIRE(ref["outputs"].size() > 0);
    REQUIRE(px.size() == ref["outputs"].size() * w * h);

    const json threads = json::object();
    ExpressionState state;
    StatsRegistry stats;
    LatestSlot<StereoFrame> slot;
    const json cfg = {{"from", "face"},       {"model", "face_mono_224_fp16.pte"},
                      {"one_euro", false},    {"calibration", {{"mode", "raw"}}}};
    PipelineDeps deps{"face", threads, [&](const std::string &) { return &slot; }, state, stats, {}, BABBLE_MODELS_DIR};
    BabbleMonoFace p(cfg, std::move(deps));
    REQUIRE(p.init());
    p.start();
    remap::Engine engine;
    engine.set_profile({});
    // Shows image i to the pipeline and returns what the remap stage makes of it.
    const auto show = [&](size_t i) {
        auto f = std::make_shared<Frame>();
        f->width = f->stride = w;
        f->height = h;
        f->data = px.data() + i * w * h;
        f->size = size_t(w) * h;
        f->capture_ns = mono_ns();
        const uint64_t t = f->capture_ns;
        slot.put({f, nullptr, t});
        ExpressionState::Snapshot snap;
        for (int k = 0; k < 2000; k++) {   // At most 10 s, for a slow first run.
            state.snapshot(snap);
            const auto it = std::find(snap.names.begin(), snap.names.end(), "jawOpen");
            if (it != snap.names.end() && snap.signals[size_t(it - snap.names.begin())].t_ns == t)
                break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::vector<remap::Engine::Output> out;
        engine.process(snap, mono_ns(), out);
        std::map<std::string, float> values;
        for (const auto &o : out)
            values[o.name] = o.mapped.value;
        return values;
    };
    const auto before = show(0);
    REQUIRE(before.count("jawOpen"));
    REQUIRE(p.set_option("addon_model", (dir / "personal.onnx").string()));
    for (size_t i = 0; i < ref["outputs"].size(); i++) {
        const auto values = show(i);
        for (size_t k = 0; k < names.size(); k++) {
            const std::string name = names[k];
            CAPTURE(name);
            REQUIRE(values.count(name));
            CHECK(std::abs(values.at(name) - std::clamp(ref["outputs"][i][k].get<float>(), 0.0f, 1.0f)) < 0.01f);
        }
    }
    CHECK(p.info()["addon_error"] == "");
    CHECK(p.info()["addon_shapes"] == names);
    // Off again: the built-in values are back.
    REQUIRE(p.set_option("addon_model", ""));
    const auto after = show(0);
    for (const auto &[name, v] : before)
        CHECK_MESSAGE(after.at(name) == Approx(v).epsilon(0.01), name);
    p.stop();
}

#pragma once

#include <array>
#include <string_view>

namespace babble::face {
// The outputs of the Baballonia mono face model are also the signal names.
inline constexpr std::array<const char *, 45> kShapes = {
    "cheekPuffLeft",   "cheekPuffRight",   "cheekSuckLeft",     "cheekSuckRight",     "jawOpen",
    "jawForward",      "jawLeft",          "jawRight",          "noseSneerLeft",      "noseSneerRight",
    "mouthFunnel",     "mouthPucker",      "mouthLeft",         "mouthRight",         "mouthRollUpper",
    "mouthRollLower",  "mouthShrugUpper",  "mouthShrugLower",   "mouthClose",         "mouthSmileLeft",
    "mouthSmileRight", "mouthFrownLeft",   "mouthFrownRight",   "mouthDimpleLeft",    "mouthDimpleRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft",
    "mouthPressRight", "mouthStretchLeft", "mouthStretchRight", "tongueOut",          "tongueUp",
    "tongueDown",      "tongueLeft",       "tongueRight",       "tongueRoll",         "tongueBendDown",
    "tongueCurlUp",    "tongueSquish",     "tongueFlat",        "tongueTwistLeft",    "tongueTwistRight",
};

// Shapes of Unified Expressions that the built-in model does not have, which an add-on model can learn. `base` is the
// built-in shape that covers this one more coarsely ("" = none): without an add-on, the shape follows it.
struct ExtraShape {
    const char *name, *base;
};
inline constexpr std::array<ExtraShape, 18> kExtraShapes = {{
    {"lipFunnelUpper", "mouthFunnel"},  {"lipFunnelLower", "mouthFunnel"},
    {"lipPuckerUpper", "mouthPucker"},  {"lipPuckerLower", "mouthPucker"},
    {"mouthUpperLeft", "mouthLeft"},    {"mouthUpperRight", "mouthRight"},
    {"mouthLowerLeft", "mouthLeft"},    {"mouthLowerRight", "mouthRight"},
    {"mouthCornerSlantLeft", ""},       {"mouthCornerSlantRight", ""},
    {"mouthTightenerLeft", ""},         {"mouthTightenerRight", ""},
    {"lipSuckCornerLeft", ""},          {"lipSuckCornerRight", ""},
    {"jawBackward", ""},                {"jawClench", ""},
    {"nasalDilationLeft", ""},          {"nasalDilationRight", ""},
}};
inline constexpr const ExtraShape *find_extra(std::string_view name) {
    for (const auto &e : kExtraShapes)
        if (name == e.name)
            return &e;
    return nullptr;
}

// An add-on model publishes its values as "_addon_<shape>", and the remap stage puts them in place of the built-in ones
// while their confidence is above 0. The raw signal "<shape>" always stays the built-in value, which corrections and
// recordings read.
inline constexpr std::string_view kAddonPrefix = "_addon_";
}

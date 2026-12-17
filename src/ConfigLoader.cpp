#include "ConfigLoader.hpp"

#include <Windows.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cwchar>
#include <filesystem>
#include <spdlog/spdlog.h>

using namespace SmoothTerrain;

void ConfigLoader::loadConfig()
{
    // current_path is the game root at load time
    const auto iniPath = std::filesystem::current_path() / "Data" / "SKSE" / "Plugins" / "SmoothTerrain.ini";

    // Clamp ints in the float domain before casting: an out-of-range float-to-int cast is UB
    s_config.subdivisions = static_cast<int>(std::clamp(
        readIniFloat(iniPath, L"iSubdivisions", DEFAULT_SUBDIVISIONS), 0.0F, static_cast<float>(MAX_SUBDIVISIONS)));
    s_config.maxRise = std::clamp(readIniFloat(iniPath, L"fMaxRise", DEFAULT_MAX_RISE), 0.0F, MAX_RISE_CAP);

    // <= 0 means no limit; otherwise at least MIN_SMOOTHED_QUADS. The loaded grid caps it at runtime.
    constexpr float SMOOTHED_QUADS_PARSE_CAP = 1000.0F;
    const auto rawQuads = static_cast<int>(
        std::clamp(readIniFloat(iniPath, L"iSmoothedQuads", DEFAULT_SMOOTHED_QUADS), 0.0F, SMOOTHED_QUADS_PARSE_CAP));
    s_config.smoothedQuads = rawQuads <= 0 ? 0 : std::max(rawQuads, MIN_SMOOTHED_QUADS);

    s_config.gradientStep = static_cast<int>(
        std::clamp(readIniFloat(iniPath, L"iGradientStep", DEFAULT_GRADIENT_STEP), 0.0F, SMOOTHED_QUADS_PARSE_CAP));

    spdlog::info("Config Loaded: Subdivisions: {}", s_config.subdivisions);
    spdlog::info("Config Loaded: Max Rise: {}", s_config.maxRise);
    spdlog::info("Config Loaded: Smoothed Quads: {}", s_config.smoothedQuads);
    spdlog::info("Config Loaded: Gradient Step: {}", s_config.gradientStep);
}

auto ConfigLoader::getSubdivisions() -> int { return s_config.subdivisions; }

auto ConfigLoader::getMaxRise() -> float { return s_config.maxRise; }

auto ConfigLoader::getSmoothedQuads() -> int { return s_config.smoothedQuads; }

auto ConfigLoader::getGradientStep() -> int { return s_config.gradientStep; }

auto ConfigLoader::readIniFloat(const std::filesystem::path& path,
                                const wchar_t* key,
                                float defVal) -> float
{
    if (!std::filesystem::exists(path)) {
        return defVal;
    }

    std::array<wchar_t, INI_BUFFER_SIZE> buffer {};
    const auto pathStr = path.wstring();
    GetPrivateProfileStringW(L"General", key, L"", buffer.data(), static_cast<DWORD>(buffer.size()), pathStr.c_str());

    if (buffer.at(0) == L'\0') {
        return defVal;
    }

    // Unparsable or non-finite values would poison the clamps
    wchar_t* end = nullptr;
    const float parsed = std::wcstof(buffer.data(), &end);
    if (end == buffer.data() || !std::isfinite(parsed)) {
        return defVal;
    }
    return parsed;
}

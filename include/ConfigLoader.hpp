#pragma once

#include <cstddef>
#include <filesystem>

namespace SmoothTerrain {

/**
 * @brief Reads Data/SKSE/Plugins/SmoothTerrain.ini once at load; getters never touch the disk
 *
 * Missing files, keys or unparsable values fall back to the defaults.
 */
class ConfigLoader {
private:
    constexpr static float DEFAULT_SUBDIVISIONS = 1.0F;
    constexpr static float DEFAULT_MAX_RISE = 3.0F;
    constexpr static float MAX_RISE_CAP = 100000.0F; /**< Effectively unlimited */
    constexpr static float DEFAULT_SMOOTHED_QUADS = 3.0F;
    constexpr static float DEFAULT_GRADIENT_STEP = 1.0F;

public:
    constexpr static int MIN_SMOOTHED_QUADS = 2; /**< Smallest non-zero radius (3x3 quads), so stitched border
                                                    lines never sit at the player's feet */

private:
public:
    constexpr static int MAX_SUBDIVISIONS = 3; /**< Level 4 would overflow BSTriShape's 16-bit vertex count */

private:
    struct ConfigMap {
        int subdivisions {}; /**< Halvings per 128-unit land quad edge (0-3) */
        float maxRise {}; /**< World units the spline may rise above the surrounding original verts */
        int smoothedQuads {}; /**< Full-level square radius in quads, counting the player's; 0 = no limit */
        int gradientStep {}; /**< Quads per one-level drop past the square; 0 = straight to vanilla */
    };

    static inline ConfigMap s_config;

    constexpr static size_t INI_BUFFER_SIZE = 64;

public:
    static void loadConfig();

    /**
     * @brief Subdivision level: 0 = vanilla mesh, max 3
     */
    static auto getSubdivisions() -> int;

    /**
     * @brief World units the height spline may rise above the highest surrounding original vert
     *
     * Caps upward overshoot so new terrain cannot poke through statics the vanilla surface
     * cleared. Dips are never capped. 0 pins the curve to the verts, MAX_RISE_CAP disables it.
     */
    static auto getMaxRise() -> float;

    /**
     * @brief Radius of the full-level square around the player, in landscape quads (2048 units)
     *
     * Counts the player's quad: n covers (2n-1) x (2n-1) quads. 0 = every loaded quad.
     */
    static auto getSmoothedQuads() -> int;

    /**
     * @brief Quads of distance per one-level drop beyond the full-level square; 0 = no gradient
     */
    static auto getGradientStep() -> int;

private:
    /**
     * @brief Reads a float from [General]; defVal when missing or unparsable
     */
    static auto readIniFloat(const std::filesystem::path& path,
                             const wchar_t* key,
                             float defVal) -> float;
};

} // namespace SmoothTerrain

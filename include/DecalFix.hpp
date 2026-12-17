#pragma once

#include "TerrainSubdivision.hpp"

#include "PCH.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace SmoothTerrain {

/**
 * @brief Makes the engine's decal builder work on subdivided land quads
 *
 * The builder reads landscape triangles from the engine's shared 17x17 index list but loops
 * over the shape's own triangleCount, so on a subdivided quad it runs off the end of the list
 * (broken decals, eventually a crash). The hooks hand it the subdivided list instead, cut
 * down to the grid cells under the decal's box so a footprint costs what it does in vanilla.
 */
class DecalFix {
public:
    DecalFix() = delete;

    /**
     * @brief Installs the decal hooks; requires SKSE::AllocTrampoline. No-op when subdivision is off.
     */
    static void install();

    /**
     * @brief Whether both hooks are in, i.e. the decal builder is safe on subdivided quads
     */
    [[nodiscard]] static auto isInstalled() -> bool { return s_installed; }

    /**
     * @brief The ground area a decal's box covers, in its target's model space
     *
     * Derived from the clip planes, so only valid once the engine's build has set them.
     *
     * @return std::optional<TerrainSubdivision::Area> Slightly padded area; nullopt when the
     *         planes do not describe a box
     */
    [[nodiscard]] static auto
    footprintOf(const RE::BSTempEffectSimpleDecal& decal) -> std::optional<TerrainSubdivision::Area>;

    /**
     * @brief Renderer data of the subdivided mesh a decal was last built on (compare only)
     *
     * Decals build up to a frame before they attach, so this can differ from the shape's
     * current mesh. nullptr when not built on a subdivided quad.
     */
    [[nodiscard]] static auto fittedMeshOf(const RE::BSTempEffectSimpleDecal& decal) -> const void*;

    /**
     * @brief Overrides fittedMeshOf for a decal; nullptr forgets it
     */
    static void setFittedMesh(const RE::BSTempEffectSimpleDecal& decal,
                              const void* mesh);

private:
    constexpr static std::size_t K_MAX_FITTED_MESHES = 4096; /**< Cleared past this; stale entries pile up */

    static inline bool s_installed = false;
    static inline std::mutex s_fittedMutex;
    static inline std::unordered_map<const RE::BSTempEffectSimpleDecal*, const void*>
        s_fittedMeshes; /**< Keyed by address, no references; a reused address rebuilds its entry first */

    /**
     * @brief Call-site hook around the decal builder's triangle collection
     */
    struct CollectHook {
        static auto thunk(RE::BSTempEffectSimpleDecal* decal,
                          RE::BSTriShape* shape) -> std::uintptr_t;
        static inline REL::Relocation<decltype(thunk)> s_func;

        /**
         * @brief Index list for the shape being decaled on this thread while the collector
         * runs; nullptr leaves the engine's list in charge
         */
        static inline thread_local const std::uint16_t* s_indices = nullptr;
    };

    /**
     * @brief Call-site hook on the engine's shared land index list getter
     */
    struct IndexListHook {
        static auto thunk() -> const std::uint16_t*;
        static inline REL::Relocation<decltype(thunk)> s_func;
    };

    /**
     * @brief The subdivided index list for a shape, or nullptr if this plugin did not build it
     */
    static auto landIndicesFor(RE::BSTriShape* shape) -> const std::uint16_t*;
};

} // namespace SmoothTerrain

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
 * @brief Keeps the engine's decal projection working on subdivided landscape
 *
 * Decals that clip themselves to the surface they land on (blood, scorch marks, and the
 * footprints mods build on the same system) are BSTempEffectSimpleDecal: on creation the
 * engine walks the triangles of the geometry under the decal and clips them against the
 * decal's box. Those triangles normally come from the shape's own CPU side index data, which
 * landscape shapes do not have - every land quad shares one static 17x17 index list instead,
 * so the collector special cases the landscape material and fetches that engine global.
 *
 * The loop bound, however, still comes from the shape's own triangleCount. On a subdivided
 * quad that is 4^level times the 512 triangles the shared list describes, so the collector
 * runs off the end of it: the decal is projected onto whatever memory follows (misplaced,
 * stretched or invisible decals) and the vertex fetch behind those junk indices eventually
 * leaves the vertex buffer and crashes the game.
 *
 * This class hands the collector the matching index list instead. One call-site hook on the
 * collector records the subdivided list belonging to the shape being decaled, a second one on
 * the engine's land-index-list getter returns it in place of the 17x17 list. Both are
 * call-site patches, so other plugins can still detour either function, and anything that is
 * not one of our subdivided quads keeps using the engine's own list.
 *
 * The collector clips every triangle of the shape, however small the decal - fine for the 512
 * of a vanilla quad, but a level 2 quad has 8,192 and a level 3 quad 32,768, so each footprint
 * would cost 16 or 64 times what it does in vanilla. The hook therefore only hands over the
 * triangles of the grid cells under the decal's box (a dozen or so for a footprint), together
 * with a stand-in for the shape that states their count. The collector drops all the others
 * anyway, so the resulting decal is the same.
 */
class DecalFix {
public:
    DecalFix() = delete;

    /**
     * @brief Installs the decal hooks; requires SKSE::AllocTrampoline beforehand
     *
     * Does nothing when subdivision is disabled or the runtime is unsupported - the vanilla
     * land mesh matches the engine's index list and needs no fix.
     */
    static void install();

    /**
     * @brief Whether both hooks went in, i.e. the engine's decal builder is safe to run on
     * subdivided land quads
     */
    [[nodiscard]] static auto isInstalled() -> bool { return s_installed; }

    /**
     * @brief The ground area a decal's box covers, in the model space of the shape it is built on
     *
     * Derived from the six clip planes the engine's build sets up, so it is only known once
     * that has run (or is past that point, as inside the collector).
     *
     * @param decal The decal (only read)
     * @return std::optional<TerrainSubdivision::Area> The area, a little generous so that rounding
     *         never cuts into the box; nullopt when the planes do not describe a box
     */
    [[nodiscard]] static auto
    footprintOf(const RE::BSTempEffectSimpleDecal& decal) -> std::optional<TerrainSubdivision::Area>;

    /**
     * @brief The subdivided land mesh a decal currently fits
     *
     * Noted at every build, whichever thread it runs on. Decals are built up to a frame before
     * they are attached, so "lies on this shape" does not imply "was built on its current mesh".
     *
     * @param decal The decal (only its address is used)
     * @return const void* The mesh's renderer data, to compare and never to follow; nullptr when
     *         the decal was not built on a subdivided quad, or that is not known
     */
    [[nodiscard]] static auto fittedMeshOf(const RE::BSTempEffectSimpleDecal& decal) -> const void*;

    /**
     * @brief Changes what fittedMeshOf returns for a decal
     *
     * @param decal The decal (only its address is used)
     * @param mesh Renderer data the decal fits as well, or nullptr to forget about it
     */
    static void setFittedMesh(const RE::BSTempEffectSimpleDecal& decal,
                              const void* mesh);

private:
    constexpr static std::size_t K_MAX_FITTED_MESHES = 4096; /**< Entries of decals long gone pile up until then;
                                                                  starting over only costs a few rebuilds */

    static inline bool s_installed = false; /**< Set once by install() after both hooks are in */
    static inline std::mutex s_fittedMutex;
    static inline std::unordered_map<const RE::BSTempEffectSimpleDecal*, const void*>
        s_fittedMeshes; /**< See fittedMeshOf. Never holds a reference: a decal reusing the address of a dead
                             one goes through its own build, and so through its own entry, first */

    /**
     * @brief Call-site hook around the decal builder's triangle collection pass
     */
    struct CollectHook {
        static auto thunk(RE::BSTempEffectSimpleDecal* decal,
                          RE::BSTriShape* shape) -> std::uintptr_t;
        static inline REL::Relocation<decltype(thunk)> s_func; /**< The unpatched collector */

        /**
         * @brief Index list of the land shape currently being decaled on this thread
         *
         * Only set while the collector runs, and only for shapes this plugin subdivided;
         * nullptr means "not ours", which leaves the engine's own list in charge. Decals are
         * built on more than one thread, hence thread local.
         */
        static inline thread_local const std::uint16_t* s_indices = nullptr;
    };

    /**
     * @brief Call-site hook on the engine's shared land index list getter
     */
    struct IndexListHook {
        static auto thunk() -> const std::uint16_t*;
        static inline REL::Relocation<decltype(thunk)> s_func; /**< The unpatched getter */
    };

    /**
     * @brief Looks up the index list that describes a shape's triangles
     *
     * @param shape The shape a decal is being projected onto
     * @return const std::uint16_t* The subdivided list for that shape, or nullptr for
     *         anything this plugin did not build (including vanilla 17x17 land quads)
     */
    static auto landIndicesFor(RE::BSTriShape* shape) -> const std::uint16_t*;
};

} // namespace SmoothTerrain

#pragma once

#include "Offsets.hpp"
#include "TerrainSubdivision.hpp"

#include "PCH.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <unordered_set>

namespace SmoothTerrain {

/**
 * @brief Re-fits the decals lying on a land quad whenever the falloff swaps that quad's mesh
 *
 * A BSTempEffectSimpleDecal is built once: it clips the triangles of the shape it landed on
 * against its box and keeps its own copy of the result, a separate BSTriShape attached to a
 * BGSDecalNode next to the land shape. Nothing ever rebuilds it, so when TerrainFalloff later
 * swaps the land shape's buffers the decal keeps the old surface - where the new mesh rises
 * above it the ground covers the decal, where it sinks the decal hovers.
 *
 * Decals made in play (combat blood, scorch marks) are rarely affected: they appear next to
 * the player on an already-smoothed quad. CK-placed decals - texture set references, about
 * 2,500 in Skyrim.esm (ground blood sprays, burn marks, Falmer glow) - always are: they are
 * projected when their cell attaches, and every quad attaches with its vanilla mesh (the
 * falloff smooths only afterwards, see TerrainFalloff). Every level change after that (moving
 * closer, moving away) invalidates them again.
 *
 * So after each swap, the decals whose target is the swapped shape are queued and rebuilt on
 * the main thread. A rebuild re-runs the engine's own build (K_DECAL_INITIALIZE) on the
 * existing decal against the shape's current mesh - through DecalFix's hooks, which is what
 * makes the builder safe on subdivided quads - and then moves the new buffers into the
 * geometry that is already attached and textured, the same three-field swap TerrainFalloff
 * does on land shapes. Materials, the decal node, culling registrations and fade handling all
 * keep pointing at the object they already know.
 *
 * Mods that leave footprints can put hundreds of decals on the ground, and one step across a
 * quad border re-meshes many quads, so the work is bounded three ways:
 *  - A rebuild only looks at the triangles under the decal (see DecalFix).
 *  - About half of all swaps only re-match a quad's border to a neighbor that changed level.
 *    Decals that fit the old mesh and lie away from that border fit the new one as well, and
 *    are not queued.
 *  - The queue is worked off under a time budget per frame: right after the swap, so a handful
 *    of decals never shows the old shape on the new ground, and whatever is left in the
 *    following frames. Placed decals go first. The frames are counted by a hook on the
 *    engine's own per-frame decal pass, because SKSE runs its task queue until it is empty - a
 *    task that queues its successor runs it in the same frame.
 *
 * The engine's build is written to run once per decal, which shapes the details:
 *  - It accumulates into its vertex/triangle counters and never resets them, so they are
 *    zeroed before each rebuild.
 *  - It leaves scratch memory behind (a source-vertex remap table and the vertex dedup array)
 *    that the engine releases in its attach step, followed by setting a "scratch released"
 *    byte that makes later releases skip the work arrays. Each rebuild is followed by the same
 *    release (K_DECAL_RELEASE_SCRATCH) with that byte briefly cleared.
 *  - It converts the decal's orientation and size into the target's model space in place, by
 *    the target's world rotation and scale. Re-running it is only a no-op for a target with
 *    identity rotation and unit scale - which every land quad has - so any other target is
 *    left alone.
 *  - The steep-face fade threshold it applies is an engine global that every new decal
 *    overwrites, so a rebuild uses whatever the latest decal set - the same as the engine's
 *    own deferred builds, which also run after other decals were created.
 *
 * Threading: everything here runs on the main thread, as SKSE tasks - except for FrameHook,
 * which therefore never touches the queue and only starts such a task. That is also where the
 * engine changes the decal lists of non-skinned BGSDecalNodes: decals are added only by its
 * attach step, run from the decal manager's main-loop update or its flush in the cell's
 * ApplyAllDecals pass, and removed by the decal's own update. Only skinned nodes (actors) get
 * decals from other threads, and those are skipped.
 */
class DecalReprojection {
public:
    DecalReprojection() = delete;

    /**
     * @brief A mesh swap that left the inside of the quad as it was
     */
    struct BorderSwap {
        const void* replaced {}; /**< Renderer data of the old mesh; only compared */
        TerrainSubdivision::Area unchanged; /**< Where the new mesh is identical to it (mesh-local) */
    };

    /**
     * @brief Enables re-projection; call after DecalFix::install, requires SKSE::AllocTrampoline
     *
     * Stays off unless the falloff is running (nothing else swaps land meshes) and DecalFix's
     * hooks are in (without them the engine's builder runs off the end of the shared 17x17
     * land index list on a subdivided quad). Also refuses when K_DECAL_RELEASE_SCRATCH does
     * not start with the expected bytes. Without a call site for the per-frame hook it works,
     * but rebuilds everything that is queued at once.
     */
    static void install();

    /**
     * @brief Queues the decals lying on a land shape whose mesh was just swapped
     *
     * Main thread only, right after the swap. Cheap when the quad carries no decals - which
     * is almost all of them - and schedules the rebuild work otherwise.
     *
     * @param shape The land quad shape that now renders a different mesh
     * @param borderSwap Set when the new mesh differs from the old one at the quad's borders
     *        only; nullopt when all of it changed
     */
    static void onMeshSwapped(RE::BSTriShape* shape,
                              const std::optional<BorderSwap>& borderSwap = std::nullopt);

private:
    /**
     * @brief Call-site hook around the engine's per-frame decal pass: starts a new time budget
     * and gets leftover work going again
     */
    struct FrameHook {
        static void thunk(RE::BGSDecalManager* manager);
        static inline REL::Relocation<decltype(thunk)> s_func; /**< The unpatched update */
    };

    constexpr static std::uint32_t K_STATE_ATTACHED = 7; /**< BSTempEffectSimpleDecal::state once the attach
                                                            step ran (a failed build also ends at 7, but
                                                            without the scratch-released byte) */
    constexpr static float K_IDENTITY_EPSILON = 1.0e-5F; /**< Tolerance of the identity / unit-scale target check */
    constexpr static int K_DECAL_VERTEX_CAP = 512; /**< Vertices the engine's build scratch holds; it stops adding
                                                      triangles at the first one that would not fit */
    constexpr static int K_MAX_PIECE_VERTICES = 9; /**< Most vertices one clipped triangle can add (three corners,
                                                      one more per box plane cut) */

    /**
     * @brief BSTempEffectSimpleDecal members past CommonLibSSE-NG's verified part of the layout
     *
     * The header's members from 0x98 on do not match the engine (and VR moves them, see
     * Offsets::decalLayoutShift), so these are raw offsets, verified in IDA on 1.5.97,
     * 1.6.1170, 1.7.99 and VR 1.4.15.
     */
    struct Layout {
        std::size_t counts {}; /**< int vertex count (used as int16), then u32 triangle count */
        std::size_t firstBuffer {}; /**< First of the eleven build pointers: work arrays, final arrays, remap table */
        std::size_t dedupSize {}; /**< u32 size of the vertex dedup BSTArray */
        std::size_t target {}; /**< NiPointer<NiAVObject>: the geometry the decal was projected onto */
    };
    constexpr static std::size_t K_BUILD_BUFFER_COUNT = 11; /**< Pointers from Layout::firstBuffer on, all null
                                                               between builds */

    /**
     * @brief One decal waiting for its rebuild
     */
    struct Pending {
        RE::NiPointer<RE::BSTempEffectSimpleDecal> decal; /**< Keeps the decal (and through it the shape) alive */
        RE::BSTriShape* shape {}; /**< The decal's target when queued. The decal holds the reference, so this
                                       may only be followed while it is still the decal's target */
    };

    /**
     * @brief Queues one main-thread drain pass unless one is already queued
     */
    static void scheduleDrain();

    /**
     * @brief Rebuilds queued decals until the frame budget is spent; FrameHook sees to the rest
     */
    static void drain();

    /**
     * @brief Rebuilds one decal against its target's current mesh
     *
     * @return bool True when the attached geometry now holds the new buffers
     */
    static auto rebuild(RE::BSTempEffectSimpleDecal& decal,
                        RE::BSTriShape& shape) -> bool;

    /**
     * @brief Whether a decal finished its first build and attach, with nothing left over
     *
     * Decals still waiting for their first build need nothing (they will build against the
     * current mesh), and any other state is one this class does not understand.
     */
    [[nodiscard]] static auto isSettled(const RE::BSTempEffectSimpleDecal& decal) -> bool;

    /**
     * @brief The geometry a decal was projected onto
     */
    [[nodiscard]] static auto targetOf(const RE::BSTempEffectSimpleDecal& decal) -> RE::NiAVObject*;

    /**
     * @brief Whether rebuilding against this target leaves the decal's orientation and size as they are
     */
    [[nodiscard]] static auto hasNeutralTransform(const RE::NiAVObject& target) -> bool;

    /**
     * @brief Address of a raw member of a decal
     */
    template <class T>
    [[nodiscard]] static auto member(const RE::BSTempEffectSimpleDecal& decal,
                                     std::size_t offset) -> T*
    {
        return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(&decal) + offset);
    }

    static inline bool s_enabled = false;
    static inline Layout s_layout {};
    static inline REL::Relocation<Offsets::DecalInitialize_t> s_initialize; /**< The engine's decal build */
    static inline REL::Relocation<Offsets::DecalReleaseScratch_t> s_releaseScratch; /**< Its scratch release */

    static inline bool s_frameHooked = false; /**< Set once by install(); without it there is no time budget */
    static inline std::atomic<std::uint32_t> s_frame {0}; /**< Frames seen by FrameHook */
    static inline std::atomic_bool s_leftover {false}; /**< The last pass ran out of budget */
    static inline std::atomic_bool s_drainQueued {false};

    // Main thread only: queued from TerrainFalloff's swaps, drained by SKSE tasks
    static inline std::uint32_t s_budgetFrame = 0; /**< The frame s_spent belongs to */
    static inline std::chrono::steady_clock::duration s_spent {}; /**< Time the rebuilds took in that frame */
    static inline std::deque<Pending> s_queue;
    static inline std::unordered_set<const RE::BSTempEffectSimpleDecal*> s_queued; /**< Dedup: a quad can swap
                                                                                       again before its decals ran */
    static inline bool s_warnedUnsettled = false; /**< Log the unexpected-state skip once */
};

} // namespace SmoothTerrain

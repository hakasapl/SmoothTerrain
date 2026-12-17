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
 * @brief Rebuilds the decals on a land quad after the falloff swaps its mesh
 *
 * A BSTempEffectSimpleDecal keeps its own clipped copy of the surface it was built on, so a
 * mesh swap leaves it buried or floating. This matters most for CK-placed decals (texture set
 * refs), which always build on the vanilla mesh when their cell attaches.
 *
 * After a swap the decals targeting that shape are queued and re-run through the engine's
 * own build (K_DECAL_INITIALIZE, made safe by DecalFix), and the new buffers are swapped into
 * the already attached geometry. Work is bounded per frame by a time budget; decals away from
 * the border of a border-only swap are skipped, placed decals go first.
 *
 * The engine's build is meant to run once, so a rebuild zeroes its counters first, releases
 * its leftover scratch afterwards (K_DECAL_RELEASE_SCRATCH), and is only done for targets with
 * identity rotation and unit scale (it converts the decal's transform in place).
 *
 * Main thread only (SKSE tasks), except FrameHook, which only starts a task. Decals on skinned
 * nodes are skipped, since those get decals from other threads.
 */
class DecalReprojection {
public:
    DecalReprojection() = delete;

    /**
     * @brief A mesh swap that only changed the quad's border lines
     */
    struct BorderSwap {
        const void* replaced {}; /**< Renderer data of the old mesh; compare only */
        TerrainSubdivision::Area unchanged; /**< Where the new mesh equals the old one (mesh-local) */
    };

    /**
     * @brief Enables re-projection; call after DecalFix::install, requires SKSE::AllocTrampoline
     *
     * Stays off without the falloff, without DecalFix's hooks, or when K_DECAL_RELEASE_SCRATCH
     * does not match its expected prologue. Without the frame hook there is no per-frame budget.
     */
    static void install();

    /**
     * @brief Queues the decals on a land shape whose mesh was just swapped; main thread only
     *
     * @param borderSwap Set when only the border lines changed; nullopt when the whole mesh did
     */
    static void onMeshSwapped(RE::BSTriShape* shape,
                              const std::optional<BorderSwap>& borderSwap = std::nullopt);

private:
    /**
     * @brief Call-site hook on the engine's per-frame decal pass: starts a new frame budget
     */
    struct FrameHook {
        static void thunk(RE::BGSDecalManager* manager);
        static inline REL::Relocation<decltype(thunk)> s_func;
    };

    constexpr static std::uint32_t K_STATE_ATTACHED = 7; /**< Decal state after attach (a failed build also
                                                            ends at 7, without the scratch-released byte) */
    constexpr static float K_IDENTITY_EPSILON = 1.0e-5F;
    constexpr static int K_DECAL_VERTEX_CAP = 512; /**< Build scratch capacity; the engine stops at the first
                                                      triangle that would not fit */
    constexpr static int K_MAX_PIECE_VERTICES = 9; /**< Most vertices one clipped triangle can add */

    /**
     * @brief Raw BSTempEffectSimpleDecal offsets past CommonLibSSE-NG's correct layout
     *
     * Verified in IDA on 1.5.97, 1.6.1170, 1.7.99 and VR 1.4.15 (VR shifts them, see
     * Offsets::decalLayoutShift).
     */
    struct Layout {
        std::size_t counts {}; /**< int vertex count (used as int16), then u32 triangle count */
        std::size_t firstBuffer {}; /**< First of the build pointers: work arrays, final arrays, remap table */
        std::size_t dedupSize {}; /**< u32 size of the vertex dedup BSTArray */
        std::size_t target {}; /**< NiPointer<NiAVObject>: the geometry the decal was built on */
    };
    constexpr static std::size_t K_BUILD_BUFFER_COUNT = 11; /**< Pointers from firstBuffer on, null between builds */

    /**
     * @brief One decal waiting for its rebuild
     */
    struct Pending {
        RE::NiPointer<RE::BSTempEffectSimpleDecal> decal; /**< Keeps the decal (and its target) alive */
        RE::BSTriShape* shape {}; /**< Target when queued; only follow while it is still the decal's target */
    };

    /**
     * @brief Queues one main-thread drain unless one is already queued
     */
    static void scheduleDrain();

    /**
     * @brief Rebuilds queued decals until the frame budget is spent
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
     * @brief Whether a decal finished its first build and attach cleanly
     */
    [[nodiscard]] static auto isSettled(const RE::BSTempEffectSimpleDecal& decal) -> bool;

    [[nodiscard]] static auto targetOf(const RE::BSTempEffectSimpleDecal& decal) -> RE::NiAVObject*;

    /**
     * @brief Whether a rebuild against this target leaves the decal's transform unchanged
     */
    [[nodiscard]] static auto hasNeutralTransform(const RE::NiAVObject& target) -> bool;

    template <class T>
    [[nodiscard]] static auto member(const RE::BSTempEffectSimpleDecal& decal,
                                     std::size_t offset) -> T*
    {
        return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(&decal) + offset);
    }

    static inline bool s_enabled = false;
    static inline Layout s_layout {};
    static inline REL::Relocation<Offsets::DecalInitialize_t> s_initialize;
    static inline REL::Relocation<Offsets::DecalReleaseScratch_t> s_releaseScratch;

    static inline bool s_frameHooked = false;
    static inline std::atomic<std::uint32_t> s_frame {0}; /**< Frames seen by FrameHook */
    static inline std::atomic_bool s_leftover {false}; /**< The last drain ran out of budget */
    static inline std::atomic_bool s_drainQueued {false};

    // Main thread only
    static inline std::uint32_t s_budgetFrame = 0; /**< Frame s_spent belongs to */
    static inline std::chrono::steady_clock::duration s_spent {};
    static inline std::deque<Pending> s_queue;
    static inline std::unordered_set<const RE::BSTempEffectSimpleDecal*> s_queued; /**< Dedup */
    static inline bool s_warnedUnsettled = false;
};

} // namespace SmoothTerrain

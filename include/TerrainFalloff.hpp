#pragma once

#include "TerrainSubdivision.hpp"

#include "PCH.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace SmoothTerrain {

/**
 * @brief Decides which land quads render smoothed, and at which level, as the player moves
 *
 * Levels are set per landscape quad (2048 units) by Chebyshev distance from the player's quad:
 * full iSubdivisions inside the iSmoothedQuads square, then one level less every
 * iGradientStep quads (or straight to vanilla when 0), capped at the loaded grid. Each shared
 * border renders at the lower of its two quads' levels; edges facing a quad this plugin does
 * not control pin to the vanilla line.
 *
 * Kept stutter-free by: building off the main thread from immutable snapshots, swapping
 * meshes on the main thread as a few field writes (SKSE tasks), keeping the vanilla buffers
 * for instant reverts, releasing everything on the worker, and holding builds while cells load.
 *
 * Region passes are triggered by player cell changes, cell attach/detach, quad registrations,
 * the worker's player-quad poll, and retries. Rendered shapes are found through the scene
 * graph (children of LoadedLandData::mesh), not LoadedLandData::geom, which only holds the
 * rendered shape for the last quadrant.
 */
class TerrainFalloff {
public:
    /**
     * @brief Enables the falloff when subdivision is on and the runtime is supported
     */
    static void install();

    /**
     * @brief Whether the build hook should register quads
     */
    [[nodiscard]] static auto isEnabled() -> bool;

    /**
     * @brief Registers the event sinks; call on SKSE's kDataLoaded
     */
    static void onDataLoaded();

    /**
     * @brief Starts tracking a freshly built vanilla land quad
     *
     * Runs during cell attach on the land build thread, so it only validates, records the
     * vanilla buffers and queues a pass - no copies.
     *
     * @param quad 0 = SW, 1 = SE, 2 = NW, 3 = NE
     */
    static void registerQuad(RE::BSTriShape* shape,
                             std::uint32_t quad);

    TerrainFalloff() = delete;

private:
    constexpr static int K_DEFAULT_LOADED_RADIUS = 2; /**< uGridsToLoad=5, if the grid array is unavailable */
    constexpr static std::chrono::seconds K_PRUNE_MIN_AGE {5}; /**< Fresh shapes may briefly be referenced only by
                                                                  us before the engine attaches them */
    constexpr static std::chrono::milliseconds K_BUILD_QUIET_PERIOD {250}; /**< Builds wait until land builds
                                                                              (cell loads) were quiet this long */
    constexpr static std::chrono::milliseconds K_BUILD_SPACING {8}; /**< Pause between builds */
    constexpr static std::chrono::milliseconds K_PLAYER_POLL_INTERVAL {200}; /**< Player quad poll interval */

    /**
     * @brief One registered land quad
     */
    struct Entry {
        RE::NiPointer<RE::BSTriShape> shape; /**< Strong ref; its address is the registry key */
        std::shared_ptr<const TerrainSubdivision::QuadSnapshot> snapshot; /**< Captured lazily on first build */
        std::uint64_t vertexDesc {};
        std::uint32_t quad {};
        TerrainSubdivision::MeshBuffers vanilla; /**< Engine buffers, kept for instant reverts */
        std::optional<TerrainSubdivision::MeshBuffers> smoothed; /**< Installed smoothed set */
        std::uint8_t appliedLevel {}; /**< Level of the installed set (0 = vanilla) */
        TerrainSubdivision::EdgeLevels appliedEdgeLevels {};
        std::uint8_t wantLevel {}; /**< Target level, possibly still building */
        TerrainSubdivision::EdgeLevels wantEdgeLevels {};
        std::uint64_t generation {}; /**< A worker result must match this to be applied */
        std::chrono::steady_clock::time_point registeredAt;
        bool seen {}; /**< Scratch: found in the loaded grid this pass */
    };

    /**
     * @brief One build handed to the worker; self-contained
     */
    struct Job {
        RE::BSTriShape* key {}; /**< Registry key; never dereferenced off-main */
        RE::NiPointer<RE::BSTriShape> keepAlive;
        std::shared_ptr<const TerrainSubdivision::QuadSnapshot> snapshot;
        int level {};
        TerrainSubdivision::EdgeLevels edgeLevels {};
        std::uint64_t generation {};
    };

    /**
     * @brief Queues a region pass on cell attach/detach
     */
    struct CellSink final : RE::BSTEventSink<RE::TESCellAttachDetachEvent> {
        auto ProcessEvent(const RE::TESCellAttachDetachEvent* event,
                          RE::BSTEventSource<RE::TESCellAttachDetachEvent>* source)
            -> RE::BSEventNotifyControl override;
    };

    /**
     * @brief Queues a region pass when the player enters a cell
     */
    struct PlayerCellSink final : RE::BSTEventSink<RE::BGSActorCellEvent> {
        auto ProcessEvent(const RE::BGSActorCellEvent* event,
                          RE::BSTEventSource<RE::BGSActorCellEvent>* source) -> RE::BSEventNotifyControl override;
    };

    /**
     * @brief Queues one main-thread region pass unless one is already queued; any thread
     */
    static void scheduleRecompute();

    /**
     * @brief The region pass; main thread only
     *
     * Sets every tracked quad's target, reverts instantly where smoothing goes away and queues
     * builds where it is missing. Quads not found in the loaded grid revert, and are pruned once
     * nothing else references them.
     */
    static void recompute();

    /**
     * @brief Puts the vanilla buffers back; main thread, s_entryMutex held
     */
    static void revertEntry(Entry& entry);

    /**
     * @brief Installs a worker-built mesh unless it went stale; main thread
     *
     * A failed build (nullopt) resets the target so a retry pass rebuilds it.
     */
    static void applyBuiltMesh(const Job& job,
                               const std::optional<TerrainSubdivision::MeshBuffers>& mesh);

    /**
     * @brief Hands builds to the worker in the given (nearest-first) order
     */
    static void enqueueJobs(std::vector<Job>&& jobs);

    /**
     * @brief Starts the worker if needed; s_jobMutex held
     */
    static void ensureWorkerLocked();

    /**
     * @brief Queues a region pass when the player crossed into another quad; worker thread
     *
     * The engine only announces cell changes. A torn read at worst causes one extra pass.
     */
    static void pollPlayerQuad();

    /**
     * @brief Drops retired shapes' last references on the worker; s_entryMutex held
     */
    static void buryShapes(std::vector<RE::NiPointer<RE::BSTriShape>>&& shapes);

    /**
     * @brief Releases a retired smoothed buffer set on the worker; s_entryMutex held
     */
    static void buryMesh(const TerrainSubdivision::MeshBuffers& mesh);

    /**
     * @brief Worker: builds meshes, posts them back as tasks, releases retired buffers
     *
     * Below-normal priority; waits out K_BUILD_QUIET_PERIOD before builds, spaces them by
     * K_BUILD_SPACING and skips stale jobs.
     */
    static void workerLoop();

    static inline bool s_enabled = false;

    static inline std::mutex s_entryMutex; /**< Guards s_entries */
    static inline std::unordered_map<RE::BSTriShape*, Entry> s_entries;
    static inline std::atomic<bool> s_recomputeQueued {false};
    static inline std::atomic<std::uint64_t> s_nextGeneration {1};
    static inline CellSink s_cellSink;
    static inline PlayerCellSink s_playerCellSink;

    static inline std::mutex s_jobMutex; /**< Guards s_jobs, the graveyards and s_workerStarted */
    static inline std::condition_variable s_jobSignal;
    static inline std::deque<Job> s_jobs;
    static inline std::vector<RE::NiPointer<RE::BSTriShape>> s_graveyard;
    static inline std::vector<TerrainSubdivision::MeshBuffers> s_meshGraveyard;
    static inline bool s_workerStarted = false;
    static inline std::atomic<std::chrono::steady_clock::duration::rep> s_lastLandBuild {}; /**< Newest
                                                                  registration time, for the quiet period */
    static inline std::atomic<std::int64_t> s_lastPlayerQuad {
        std::numeric_limits<std::int64_t>::min()}; /**< Packed (x << 32 | y) */
    static inline std::atomic<bool> s_retryPending {false}; /**< The worker schedules another pass on wakeup */
};

} // namespace SmoothTerrain

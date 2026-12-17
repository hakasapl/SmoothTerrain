#include "TerrainFalloff.hpp"

#include "ConfigLoader.hpp"
#include "DecalReprojection.hpp"
#include "Offsets.hpp"
#include "TerrainSubdivision.hpp"

#include "PCH.h"

#include <Windows.h>

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace SmoothTerrain;

void TerrainFalloff::install()
{
    if (!Offsets::isRuntimeSupported() || ConfigLoader::getSubdivisions() <= 0) {
        return;
    }

    // Every mode, including no distance limit, builds in the background rather than during cell loads
    s_enabled = true;
    if (ConfigLoader::getSmoothedQuads() <= 0) {
        spdlog::info("No smoothing distance limit (iSmoothedQuads = 0): every loaded landscape quad renders the "
                     "smoothed mesh, built in the background shortly after its cell loads");
    } else {
        const int side = (2 * ConfigLoader::getSmoothedQuads()) - 1;
        if (ConfigLoader::getGradientStep() > 0) {
            spdlog::info("Distance falloff active: a {0}x{0} landscape-quad square around the player renders "
                         "subdivision level {1} (a quad is half a grid, 2048 units), and the level drops by one "
                         "every {2} quad(s) beyond it until terrain is vanilla",
                         side,
                         ConfigLoader::getSubdivisions(),
                         ConfigLoader::getGradientStep());
        } else {
            spdlog::info("Distance falloff active: a {0}x{0} landscape-quad square around the player renders the "
                         "smoothed mesh (a quad is half a grid, 2048 units); everything further renders the "
                         "vanilla mesh (iGradientStep = 0, no gradient)",
                         side);
        }
    }
}

auto TerrainFalloff::isEnabled() -> bool { return s_enabled; }

void TerrainFalloff::onDataLoaded()
{
    if (!s_enabled) {
        return;
    }

    // Fires on every cell crossing, including into buffered cells that reattach without rebuilding land
    auto* player = RE::PlayerCharacter::GetSingleton();
    auto* playerCellSource = player != nullptr ? player->AsBGSActorCellEventSource() : nullptr;
    if (playerCellSource != nullptr) {
        playerCellSource->AddEventSink(&s_playerCellSink);
        spdlog::info("Terrain falloff player cell sink registered");
    } else {
        spdlog::warn("Player cell event source unavailable; the smoothed square only follows the player "
                     "when land builds or cell attach events arrive");
    }

    // Grid changes while the player stands still
    auto* holder = RE::ScriptEventSourceHolder::GetSingleton();
    if (holder == nullptr) {
        spdlog::warn("Script event source holder unavailable; terrain falloff runs without the cell "
                     "attach/detach trigger");
        return;
    }
    holder->AddEventSink<RE::TESCellAttachDetachEvent>(&s_cellSink);
    spdlog::info("Terrain falloff cell sink registered");

    // The worker also polls the player's quad, so start it now
    {
        const std::lock_guard<std::mutex> lock(s_jobMutex);
        ensureWorkerLocked();
    }
}

auto TerrainFalloff::CellSink::ProcessEvent(const RE::TESCellAttachDetachEvent* /*event*/,
                                            RE::BSTEventSource<RE::TESCellAttachDetachEvent>* /*source*/)
    -> RE::BSEventNotifyControl
{
    scheduleRecompute();
    return RE::BSEventNotifyControl::kContinue;
}

auto TerrainFalloff::PlayerCellSink::ProcessEvent(const RE::BGSActorCellEvent* event,
                                                  RE::BSTEventSource<RE::BGSActorCellEvent>* /*source*/)
    -> RE::BSEventNotifyControl
{
    // The matching leave event is part of the same crossing
    if (event != nullptr && event->flags == RE::BGSActorCellEvent::CellFlag::kEnter) {
        scheduleRecompute();
    }
    return RE::BSEventNotifyControl::kContinue;
}

void TerrainFalloff::registerQuad(RE::BSTriShape* shape,
                                  std::uint32_t quad)
{
    // Restarts the worker's quiet period
    s_lastLandBuild.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);

    const auto vertexDesc = TerrainSubdivision::validateQuadLayout(*shape);
    if (!vertexDesc.has_value()) {
        spdlog::debug("Quad {} kept its vanilla land mesh", quad);
        return;
    }

    // Safe off-main: the builder has not attached the shape yet
    Entry entry;
    entry.shape = RE::NiPointer<RE::BSTriShape> {shape};
    entry.vertexDesc = *vertexDesc;
    entry.quad = quad;
    entry.vanilla = TerrainSubdivision::currentMesh(*shape);
    entry.registeredAt = std::chrono::steady_clock::now();

    {
        const std::lock_guard<std::mutex> lock(s_entryMutex);
        // Cannot collide while we hold a reference; replace defensively
        const auto found = s_entries.find(shape);
        if (found != s_entries.end()) {
            revertEntry(found->second);
            s_entries.erase(found);
        }
        s_entries.emplace(shape, std::move(entry));
    }

    scheduleRecompute();
}

void TerrainFalloff::scheduleRecompute()
{
    if (s_recomputeQueued.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    const auto* taskInterface = SKSE::GetTaskInterface();
    if (taskInterface == nullptr) {
        s_recomputeQueued.store(false, std::memory_order_release);
        return;
    }
    taskInterface->AddTask([]() { recompute(); });
}

void TerrainFalloff::recompute()
{
    // Cleared first so triggers during this pass queue another one
    s_recomputeQueued.store(false, std::memory_order_release);

    const std::lock_guard<std::mutex> lock(s_entryMutex);
    if (s_entries.empty()) {
        return;
    }
    for (auto& [key, entry] : s_entries) {
        entry.seen = false;
    }

    // Without an exterior cell under the player everything reverts
    const RE::EXTERIOR_DATA* center = nullptr;
    auto* player = RE::PlayerCharacter::GetSingleton();
    auto* playerCell = player != nullptr ? player->GetParentCell() : nullptr;
    if (playerCell != nullptr && playerCell->IsExteriorCell()) {
        center = playerCell->GetCoordinates();
    }

    auto* tes = RE::TES::GetSingleton();
    auto* grid = tes != nullptr ? tes->gridCells : nullptr;

    if (center != nullptr && grid != nullptr && grid->cells != nullptr) {
        const int loadedRadius = grid->length > 0 ? (static_cast<int>(grid->length) - 1) / 2 : K_DEFAULT_LOADED_RADIUS;

        // Quad coordinates (a cell is 2x2 quads) around the quad under the player
        const auto playerPosition = player->GetPosition();
        const auto playerQuadX = static_cast<int>(std::floor(playerPosition.x / TerrainSubdivision::K_QUAD_WORLD_SIZE));
        const auto playerQuadY = static_cast<int>(std::floor(playerPosition.y / TerrainSubdivision::K_QUAD_WORLD_SIZE));
        s_lastPlayerQuad.store((static_cast<std::int64_t>(playerQuadX) << 32U)
                                   | static_cast<std::uint32_t>(playerQuadY),
                               std::memory_order_relaxed);

        const int configuredQuads = ConfigLoader::getSmoothedQuads();
        const int quadRadius = configuredQuads <= 0 ? std::numeric_limits<int>::max() : configuredQuads - 1;
        const int gradientStep = ConfigLoader::getGradientStep();
        const int maxLevel = ConfigLoader::getSubdivisions();
        const auto levelAt = [&](int quadX, int quadY) -> int {
            // Outside the loaded grid: no mesh (>> 1 floors negatives too)
            const int cellDeltaX = (quadX >> 1) - center->cellX;
            const int cellDeltaY = (quadY >> 1) - center->cellY;
            if (std::max(std::abs(cellDeltaX), std::abs(cellDeltaY)) > loadedRadius) {
                return 0;
            }
            const int distance = std::max(std::abs(quadX - playerQuadX), std::abs(quadY - playerQuadY));
            if (distance <= quadRadius) {
                return maxLevel;
            }
            if (gradientStep <= 0) {
                return 0;
            }
            const int stepsLost = ((distance - quadRadius) + gradientStep - 1) / gradientStep;
            return std::max(0, maxLevel - stepsLost);
        };
        std::vector<std::pair<int, Job>> pendingBuilds;

        // Sweep 1: find every rendered quad through the scene graph. LoadedLandData::geom is not
        // reliable: geometry init rebuilds all four slots per quadrant but attaches only the one
        // current at that quadrant's turn (verified on 1.6.1170 at 0x2A8D51, 1.7.99 at 0x2AE8A1).
        struct ResolvedQuad {
            Entry* entry;
            RE::TESObjectLAND::LoadedLandData* landData;
            int quadX;
            int quadY;
        };
        std::vector<ResolvedQuad> resolvedQuads;
        std::unordered_set<std::int64_t> participating;
        const auto packQuad = [](int quadX, int quadY) -> std::int64_t {
            return (static_cast<std::int64_t>(quadX) << 32U) | static_cast<std::uint32_t>(quadY);
        };
        for (std::uint32_t gridX = 0; gridX < grid->length; ++gridX) {
            for (std::uint32_t gridY = 0; gridY < grid->length; ++gridY) {
                auto* cell = grid->GetCell(gridX, gridY);
                if (cell == nullptr) {
                    continue;
                }
                auto* land = cell->GetRuntimeData().cellLand;
                if (land == nullptr || land->loadedData == nullptr) {
                    continue;
                }
                auto* coords = cell->GetCoordinates();
                if (coords == nullptr) {
                    continue;
                }
                for (std::uint32_t quad = 0; quad < 4; ++quad) {
                    auto* node = land->loadedData->mesh[quad];
                    if (node == nullptr) {
                        continue;
                    }
                    for (const auto& childPointer : node->GetChildren()) {
                        auto* child = childPointer.get();
                        if (child == nullptr) {
                            continue;
                        }
                        // Only registered shapes can match, so the cast is never used on foreign children
                        const auto found = s_entries.find(static_cast<RE::BSTriShape*>(child));
                        if (found == s_entries.end()) {
                            continue;
                        }
                        Entry& entry = found->second;
                        entry.seen = true;
                        const int quadX = (coords->cellX * 2) + static_cast<int>(entry.quad & 1U);
                        const int quadY = (coords->cellY * 2) + static_cast<int>(entry.quad >> 1U);
                        resolvedQuads.push_back(ResolvedQuad {
                            .entry = &entry, .landData = land->loadedData, .quadX = quadX, .quadY = quadY});
                        participating.insert(packQuad(quadX, quadY));
                    }
                }
            }
        }

        // Non-participating neighbors render meshes we do not control; their edges pin to vanilla
        const auto participatingLevelAt = [&](int quadX, int quadY) -> int {
            return participating.contains(packQuad(quadX, quadY)) ? levelAt(quadX, quadY) : 0;
        };

        // Sweep 2: each border line renders at the lower level of its two quads
        for (const auto& resolved : resolvedQuads) {
            Entry& entry = *resolved.entry;
            const int quadLevel = levelAt(resolved.quadX, resolved.quadY);
            TerrainSubdivision::EdgeLevels edgeLevels {};
            if (quadLevel > 0) {
                const auto sharedLevel = [&](int neighborX, int neighborY) -> std::uint8_t {
                    return static_cast<std::uint8_t>(std::min(quadLevel, participatingLevelAt(neighborX, neighborY)));
                };
                edgeLevels = TerrainSubdivision::EdgeLevels {.west = sharedLevel(resolved.quadX - 1, resolved.quadY),
                                                             .east = sharedLevel(resolved.quadX + 1, resolved.quadY),
                                                             .south = sharedLevel(resolved.quadX, resolved.quadY - 1),
                                                             .north = sharedLevel(resolved.quadX, resolved.quadY + 1)};
            }
            if (entry.wantLevel == quadLevel && (quadLevel == 0 || edgeLevels == entry.wantEdgeLevels)) {
                continue; // already there or on its way
            }

            if (quadLevel > 0 && entry.snapshot == nullptr) {
                // Deferred capture; the cell is loaded right now
                auto* const vanillaData = entry.vanilla.rendererData;
                if (vanillaData == nullptr || vanillaData->rawVertexData == nullptr) {
                    continue;
                }
                entry.snapshot = TerrainSubdivision::snapshotQuad(
                    *resolved.landData, vanillaData->rawVertexData, entry.quad, entry.vertexDesc);
            }

            entry.generation = s_nextGeneration.fetch_add(1, std::memory_order_relaxed);
            entry.wantLevel = static_cast<std::uint8_t>(quadLevel);
            entry.wantEdgeLevels = edgeLevels;
            if (quadLevel == 0) {
                revertEntry(entry);
            } else {
                pendingBuilds.emplace_back(
                    std::max(std::abs(resolved.quadX - playerQuadX), std::abs(resolved.quadY - playerQuadY)),
                    Job {.key = entry.shape.get(),
                         .keepAlive = entry.shape,
                         .snapshot = entry.snapshot,
                         .level = quadLevel,
                         .edgeLevels = edgeLevels,
                         .generation = entry.generation});
            }
        }

        // Nearest first
        if (!pendingBuilds.empty()) {
            std::sort(pendingBuilds.begin(), pendingBuilds.end(), [](const auto& jobA, const auto& jobB) -> bool {
                return jobA.first < jobB.first;
            });
            std::vector<Job> jobs;
            jobs.reserve(pendingBuilds.size());
            for (auto& [distance, job] : pendingBuilds) {
                jobs.push_back(std::move(job));
            }
            enqueueJobs(std::move(jobs));
        }
    } else {
        for (auto& [key, entry] : s_entries) {
            if (entry.smoothed.has_value() || entry.wantLevel != 0) {
                entry.generation = s_nextGeneration.fetch_add(1, std::memory_order_relaxed);
                revertEntry(entry);
            }
        }
    }

    // Quads not found in the loaded grid revert, and are pruned once nothing else references them
    std::vector<RE::NiPointer<RE::BSTriShape>> retired;
    const auto now = std::chrono::steady_clock::now();
    for (auto iter = s_entries.begin(); iter != s_entries.end();) {
        Entry& entry = iter->second;
        if (entry.seen) {
            ++iter;
            continue;
        }

        // Also restores the vanilla buffers before the erase, so the engine releases them as usual
        if (entry.smoothed.has_value() || entry.wantLevel != 0) {
            entry.generation = s_nextGeneration.fetch_add(1, std::memory_order_relaxed);
            revertEntry(entry);
        }

        if (entry.shape->GetRefCount() > 1 || (now - entry.registeredAt) < K_PRUNE_MIN_AGE) {
            // Young and referenced: probably mid-attach, which has no event, so retry soon
            if (entry.shape->GetRefCount() > 1 && (now - entry.registeredAt) < K_PRUNE_MIN_AGE) {
                s_retryPending.store(true, std::memory_order_relaxed);
            }
            ++iter;
            continue;
        }
        // Destroyed on the worker: each destruction releases GPU buffers
        retired.push_back(std::move(entry.shape));
        iter = s_entries.erase(iter);
    }
    if (!retired.empty()) {
        buryShapes(std::move(retired));
    }
}

void TerrainFalloff::revertEntry(Entry& entry)
{
    if (entry.smoothed.has_value()) {
        TerrainSubdivision::setMesh(*entry.shape, entry.vanilla);
        buryMesh(*entry.smoothed);
        entry.smoothed.reset();
        DecalReprojection::onMeshSwapped(entry.shape.get());
    }
    entry.appliedLevel = 0;
    entry.appliedEdgeLevels = {};
    entry.wantLevel = 0;
    entry.wantEdgeLevels = {};
}

void TerrainFalloff::applyBuiltMesh(const Job& job,
                                    const std::optional<TerrainSubdivision::MeshBuffers>& mesh)
{
    const std::lock_guard<std::mutex> lock(s_entryMutex);
    const auto found = s_entries.find(job.key);
    if (found == s_entries.end() || found->second.generation != job.generation) {
        if (mesh.has_value()) {
            buryMesh(*mesh);
        }
        return;
    }

    Entry& entry = found->second;
    if (!mesh.has_value()) {
        // Likely out of GPU memory; reset the target and let a retry pass rebuild it
        spdlog::warn("Smoothed land mesh build failed; quad {} keeps its current mesh for now", entry.quad);
        entry.wantLevel = entry.appliedLevel;
        entry.wantEdgeLevels = entry.appliedEdgeLevels;
        s_retryPending.store(true, std::memory_order_relaxed);
        return;
    }

    // At the same level only the border lines can differ, which spares most decals on the quad
    std::optional<DecalReprojection::BorderSwap> borderSwap;
    if (entry.smoothed.has_value() && entry.appliedLevel == job.level) {
        borderSwap = DecalReprojection::BorderSwap {
            .replaced = entry.smoothed->rendererData,
            .unchanged
            = TerrainSubdivision::unchangedArea(entry.quad, job.level, entry.appliedEdgeLevels, job.edgeLevels)};
    }

    TerrainSubdivision::setMesh(*entry.shape, *mesh);
    if (entry.smoothed.has_value()) {
        buryMesh(*entry.smoothed);
    }
    entry.smoothed = *mesh;
    entry.appliedLevel = static_cast<std::uint8_t>(job.level);
    entry.appliedEdgeLevels = job.edgeLevels;
    DecalReprojection::onMeshSwapped(entry.shape.get(), borderSwap);
}

void TerrainFalloff::ensureWorkerLocked()
{
    if (!s_workerStarted) {
        // Detached: joining at exit would deadlock under the loader lock
        std::thread(&TerrainFalloff::workerLoop).detach();
        s_workerStarted = true;
    }
}

void TerrainFalloff::enqueueJobs(std::vector<Job>&& jobs)
{
    const std::lock_guard<std::mutex> lock(s_jobMutex);
    ensureWorkerLocked();
    for (auto& job : jobs) {
        s_jobs.push_back(std::move(job));
    }
    s_jobSignal.notify_one();
}

void TerrainFalloff::buryShapes(std::vector<RE::NiPointer<RE::BSTriShape>>&& shapes)
{
    const std::lock_guard<std::mutex> lock(s_jobMutex);
    ensureWorkerLocked();
    for (auto& shape : shapes) {
        s_graveyard.push_back(std::move(shape));
    }
    s_jobSignal.notify_one();
}

void TerrainFalloff::buryMesh(const TerrainSubdivision::MeshBuffers& mesh)
{
    const std::lock_guard<std::mutex> lock(s_jobMutex);
    ensureWorkerLocked();
    s_meshGraveyard.push_back(mesh);
    s_jobSignal.notify_one();
}

void TerrainFalloff::pollPlayerQuad()
{
    auto* player = RE::PlayerCharacter::GetSingleton();
    if (player == nullptr) {
        return;
    }
    const auto position = player->GetPosition();
    const auto quadX = static_cast<std::int32_t>(std::floor(position.x / TerrainSubdivision::K_QUAD_WORLD_SIZE));
    const auto quadY = static_cast<std::int32_t>(std::floor(position.y / TerrainSubdivision::K_QUAD_WORLD_SIZE));
    const auto packed = (static_cast<std::int64_t>(quadX) << 32U) | static_cast<std::uint32_t>(quadY);
    if (s_lastPlayerQuad.exchange(packed, std::memory_order_relaxed) != packed) {
        scheduleRecompute();
    }
}

void TerrainFalloff::workerLoop()
{
    ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);

    for (;;) {
        Job job;
        bool haveJob = false;
        std::vector<RE::NiPointer<RE::BSTriShape>> retired;
        std::vector<TerrainSubdivision::MeshBuffers> retiredMeshes;
        {
            std::unique_lock<std::mutex> lock(s_jobMutex);
            // Timed so the wakeups double as the player quad poll
            s_jobSignal.wait_for(lock, K_PLAYER_POLL_INTERVAL, []() -> bool {
                return !s_jobs.empty() || !s_graveyard.empty() || !s_meshGraveyard.empty();
            });
            retired.swap(s_graveyard);
            retiredMeshes.swap(s_meshGraveyard);
            if (!s_jobs.empty()) {
                job = std::move(s_jobs.front());
                s_jobs.pop_front();
                haveJob = true;
            }
        }

        // Released here, off the main thread
        retired.clear();
        for (const auto& mesh : retiredMeshes) {
            TerrainSubdivision::releaseMesh(mesh);
        }

        pollPlayerQuad();

        if (s_retryPending.exchange(false, std::memory_order_relaxed)) {
            scheduleRecompute();
        }

        if (!haveJob) {
            continue;
        }

        // Wait until land builds (a cell load) have been quiet for a beat; reverts are not gated
        for (;;) {
            const auto lastBuild = std::chrono::steady_clock::duration(s_lastLandBuild.load(std::memory_order_relaxed));
            const auto sinceLastBuild = std::chrono::steady_clock::now().time_since_epoch() - lastBuild;
            if (sinceLastBuild >= K_BUILD_QUIET_PERIOD) {
                break;
            }
            std::this_thread::sleep_for(K_BUILD_QUIET_PERIOD - sinceLastBuild);
        }

        // Skip builds that already went stale
        {
            const std::lock_guard<std::mutex> lock(s_entryMutex);
            const auto found = s_entries.find(job.key);
            if (found == s_entries.end() || found->second.generation != job.generation) {
                continue;
            }
        }

        const auto mesh = TerrainSubdivision::buildSmoothedMesh(*job.snapshot, job.level, job.edgeLevels);

        std::this_thread::sleep_for(K_BUILD_SPACING);

        const auto* taskInterface = SKSE::GetTaskInterface();
        if (taskInterface == nullptr) {
            if (mesh.has_value()) {
                TerrainSubdivision::releaseMesh(*mesh);
            }
            // Same reset as applyBuiltMesh's failure path
            const std::lock_guard<std::mutex> lock(s_entryMutex);
            const auto found = s_entries.find(job.key);
            if (found != s_entries.end() && found->second.generation == job.generation) {
                found->second.wantLevel = found->second.appliedLevel;
                found->second.wantEdgeLevels = found->second.appliedEdgeLevels;
                s_retryPending.store(true, std::memory_order_relaxed);
            }
            continue;
        }
        taskInterface->AddTask([job, mesh]() { applyBuiltMesh(job, mesh); });
    }
}

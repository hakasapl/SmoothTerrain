#include "DecalReprojection.hpp"

#include "DecalFix.hpp"
#include "HookUtil.hpp"
#include "Offsets.hpp"
#include "TerrainFalloff.hpp"
#include "TerrainSubdivision.hpp"

#include "PCH.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>

using namespace SmoothTerrain;

namespace {

/**
 * @brief Main-thread rebuild time per frame; at least one rebuild always runs
 */
constexpr std::chrono::microseconds K_FRAME_BUDGET {1000};

} // namespace

void DecalReprojection::install()
{
    if (!TerrainFalloff::isEnabled() || !DecalFix::isInstalled()) {
        return;
    }

    const auto release = Offsets::K_DECAL_RELEASE_SCRATCH.address();
    const auto& prologue = Offsets::K_DECAL_RELEASE_SCRATCH_PROLOGUE;
    if (std::memcmp(reinterpret_cast<const void*>(release), prologue.data(), prologue.size()) != 0) {
        spdlog::error("Decal scratch release at {:#x} is not the expected function; decals lying on "
                      "re-smoothed terrain will keep their old shape",
                      release);
        return;
    }

    // SKSE runs its task queue until empty, so frames are counted by hooking the decal update
    const std::uintptr_t update = Offsets::K_DECAL_MANAGER_UPDATE.address();
    FrameHook::s_func = update;
    // The update has no other caller, so overshooting is harmless
    constexpr std::size_t ON_IDLE_WINDOW = 0x1000; /**< 0x4A5 on 1.5.97, 0x84F on 1.6.1170, 0x861 on 1.7.99,
                                                        0x54D on VR */
    const auto sites
        = HookUtil::redirectBranches(Offsets::K_MAIN_ON_IDLE.address(), ON_IDLE_WINDOW, update, FrameHook::thunk);
    s_frameHooked = !sites.empty();
    if (!s_frameHooked) {
        spdlog::warn("No decal manager update call site found in the main loop ({:#x}); re-projecting many "
                     "decals at once can cause a stutter",
                     Offsets::K_MAIN_ON_IDLE.address());
    }

    const std::size_t shift = Offsets::decalLayoutShift();
    s_layout = Layout {.counts = 0xF8 + shift, .firstBuffer = 0x100 + shift, .dedupSize = 0x168 + shift,
                       .target = 0x178 + shift};

    s_initialize = Offsets::K_DECAL_INITIALIZE.address();
    s_releaseScratch = release;
    s_enabled = true;
    spdlog::info("Decal re-projection installed");
}

void DecalReprojection::FrameHook::thunk(RE::BGSDecalManager* manager)
{
    s_func(manager);
    s_frame.fetch_add(1, std::memory_order_relaxed);
    if (s_leftover.load(std::memory_order_relaxed)) {
        scheduleDrain();
    }
}

void DecalReprojection::onMeshSwapped(RE::BSTriShape* shape,
                                      const std::optional<BorderSwap>& borderSwap)
{
    if (!s_enabled || shape == nullptr || shape->parent == nullptr) {
        return;
    }

    // Decals built on a shape live in BGSDecalNode siblings; skinned ones belong to actors
    std::size_t queued = 0;
    std::size_t kept = 0;
    for (const auto& child : shape->parent->GetChildren()) {
        auto* const node = netimmerse_cast<RE::BGSDecalNode*>(child.get());
        if (node == nullptr || node->GetRuntimeData().isSkinned) {
            continue;
        }
        for (const auto& effect : node->GetRuntimeData().decals) {
            auto* const decal = netimmerse_cast<RE::BSTempEffectSimpleDecal*>(effect.get());
            if (decal == nullptr || targetOf(*decal) != shape) {
                continue;
            }
            // Fitted the old mesh and lies where it did not change: still fits
            if (borderSwap.has_value() && DecalFix::fittedMeshOf(*decal) == borderSwap->replaced) {
                const auto footprint = DecalFix::footprintOf(*decal);
                if (footprint.has_value() && borderSwap->unchanged.contains(*footprint)) {
                    DecalFix::setFittedMesh(*decal, shape->GetGeometryRuntimeData().rendererData);
                    ++kept;
                    continue;
                }
            }
            if (!s_queued.insert(decal).second) {
                continue;
            }
            Pending pending {.decal = RE::NiPointer<RE::BSTempEffectSimpleDecal>(decal), .shape = shape};
            if (decal->permanent) {
                s_queue.push_front(std::move(pending)); // CK-placed decals first
            } else {
                s_queue.push_back(std::move(pending));
            }
            ++queued;
        }
    }
    if (queued > 0 || kept > 0) {
        spdlog::debug("Land mesh swapped under decals: {} to re-project, {} unaffected", queued, kept);
    }
    if (queued > 0) {
        scheduleDrain();
    }
}

void DecalReprojection::scheduleDrain()
{
    if (!s_drainQueued.exchange(true, std::memory_order_acq_rel)) {
        SKSE::GetTaskInterface()->AddTask([]() { drain(); });
    }
}

void DecalReprojection::drain()
{
    s_drainQueued.store(false, std::memory_order_release);

    // All drains within a frame share one budget
    const auto frame = s_frame.load(std::memory_order_relaxed);
    if (s_budgetFrame != frame) {
        s_budgetFrame = frame;
        s_spent = {};
    }

    std::size_t rebuilt = 0;
    while (!s_queue.empty() && (!s_frameHooked || s_spent < K_FRAME_BUDGET)) {
        const auto start = std::chrono::steady_clock::now();
        const Pending pending = std::move(s_queue.front());
        s_queue.pop_front();
        s_queued.erase(pending.decal.get());

        // Drop decals whose target, cell or attachment changed since queuing. Check the target
        // first: only the decal's reference keeps the shape alive
        auto& decal = *pending.decal;
        const bool inScene = targetOf(decal) == pending.shape && pending.shape->parent != nullptr
                          && decal.effect3D != nullptr && decal.effect3D->parent != nullptr;
        if (inScene && isSettled(decal)) {
            if (rebuild(decal, *pending.shape)) {
                ++rebuilt;
            } else {
                DecalFix::setFittedMesh(decal, nullptr); // still has its old geometry
            }
        }
        s_spent += std::chrono::steady_clock::now() - start;
    }
    s_leftover.store(!s_queue.empty(), std::memory_order_relaxed);

    if (rebuilt > 0) {
        spdlog::debug("Re-projected {} decals onto re-meshed terrain ({} still queued)", rebuilt, s_queue.size());
    }
}

auto DecalReprojection::rebuild(RE::BSTempEffectSimpleDecal& decal,
                                RE::BSTriShape& shape) -> bool
{
    // Decals with a second texture set render through a node of clones; leave those alone
    const RE::NiPointer<RE::BSGeometry> attached = decal.effect3D;
    auto* const attachedShape = attached != nullptr ? attached->AsTriShape() : nullptr;
    if (attachedShape == nullptr || !hasNeutralTransform(shape)) {
        return false;
    }

    // After attach every build pointer is null and the dedup array empty
    const auto* const buffers = member<void*>(decal, s_layout.firstBuffer);
    bool clean = *member<std::uint32_t>(decal, s_layout.dedupSize) == 0;
    for (std::size_t i = 0; i < K_BUILD_BUFFER_COUNT; ++i) {
        clean = clean && buffers[i] == nullptr;
    }
    if (!clean) {
        if (!s_warnedUnsettled) {
            s_warnedUnsettled = true;
            spdlog::warn("Found a decal holding build scratch after its attach step; leaving such "
                         "decals as they are");
        }
        return false;
    }

    // The build appends to its counters
    *member<std::uint64_t>(decal, s_layout.counts) = 0;
    const auto state = decal.state;
    const bool built = s_initialize(&decal, &shape);

    // The build stops silently at its 512-vertex cap; near the cap, keep the complete old geometry
    const auto vertices = static_cast<int>(*member<std::int16_t>(decal, s_layout.counts));
    const bool complete = vertices < K_DECAL_VERTEX_CAP - K_MAX_PIECE_VERTICES;

    // Release the leftover scratch like the attach step does; the work arrays are skipped while
    // the scratch-released byte is set
    decal.unk55 = 0;
    s_releaseScratch(&decal);
    decal.unk55 = 1;
    decal.state = state;

    // The build put a fresh shape in effect3D; the attached one stays and takes its buffers
    const RE::NiPointer<RE::BSGeometry> fresh = decal.effect3D;
    decal.effect3D = attached;
    auto* const freshShape = (built && fresh != nullptr && fresh != attached) ? fresh->AsTriShape() : nullptr;
    if (freshShape == nullptr) {
        return false;
    }
    if (!complete) {
        spdlog::debug("Decal {:p} hit the engine's vertex cap on the new mesh ({} vertices); keeping its old shape",
                      static_cast<const void*>(&decal),
                      vertices);
        return false;
    }
    const auto& attachedData = attachedShape->GetGeometryRuntimeData();
    const auto& freshData = freshShape->GetGeometryRuntimeData();
    if (std::bit_cast<std::uint64_t>(attachedData.vertexDesc) != std::bit_cast<std::uint64_t>(freshData.vertexDesc)) {
        return false;
    }

    // Swap so the fresh shape's destructor releases the old buffers
    const auto oldMesh = TerrainSubdivision::currentMesh(*attachedShape);
    TerrainSubdivision::setMesh(*attachedShape, TerrainSubdivision::currentMesh(*freshShape));
    TerrainSubdivision::setMesh(*freshShape, oldMesh);

    // Refresh the world bounds, as the attach step does
    RE::NiUpdateData update {};
    attachedShape->Update(update);

    spdlog::trace("Re-projected decal {:p}: {} -> {} triangles",
                  static_cast<const void*>(&decal),
                  oldMesh.triangleCount,
                  attachedShape->GetTrishapeRuntimeData().triangleCount);
    return true;
}

auto DecalReprojection::isSettled(const RE::BSTempEffectSimpleDecal& decal) -> bool
{
    return decal.state == K_STATE_ATTACHED && decal.unk55 != 0;
}

auto DecalReprojection::targetOf(const RE::BSTempEffectSimpleDecal& decal) -> RE::NiAVObject*
{
    return *member<RE::NiAVObject*>(decal, s_layout.target);
}

auto DecalReprojection::hasNeutralTransform(const RE::NiAVObject& target) -> bool
{
    const auto& world = target.world;
    if (std::abs(world.scale - 1.0F) > K_IDENTITY_EPSILON) {
        return false;
    }
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            const float expected = row == col ? 1.0F : 0.0F;
            if (std::abs(world.rotate.entry[row][col] - expected) > K_IDENTITY_EPSILON) {
                return false;
            }
        }
    }
    return true;
}

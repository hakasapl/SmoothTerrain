#include "DecalReprojection.hpp"

#include "DecalFix.hpp"
#include "Offsets.hpp"
#include "TerrainFalloff.hpp"
#include "TerrainSubdivision.hpp"

#include "PCH.h"

#include <spdlog/spdlog.h>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>

using namespace SmoothTerrain;

namespace {

/**
 * @brief Main-thread time one drain pass may spend before handing the rest to the next frame
 *
 * A rebuild clips every triangle of the quad (8k at level 2, 32k at level 3), so a pass
 * fits a handful of decals; at least one always runs, so the queue cannot stall.
 */
constexpr std::chrono::microseconds K_FRAME_BUDGET {1000};

} // namespace

void DecalReprojection::install()
{
    // Only the falloff swaps land meshes, and the engine's decal builder is only safe on a
    // subdivided quad with DecalFix's index list in place (both already logged why not)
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

    // VR's BSTempEffectSimpleDecal carries 0x18 more bytes ahead of these members (its frustum
    // planes block is larger); everything before 0x98 matches on all flavors
    constexpr std::size_t VR_SHIFT = 0x18;
    const std::size_t shift = REL::Module::IsVR() ? VR_SHIFT : 0;
    s_layout = Layout {.counts = 0xF8 + shift, .firstBuffer = 0x100 + shift, .dedupSize = 0x168 + shift,
                       .target = 0x178 + shift};

    s_initialize = Offsets::K_DECAL_INITIALIZE.address();
    s_releaseScratch = release;
    s_enabled = true;
    spdlog::info("Decal re-projection installed");
}

void DecalReprojection::onMeshSwapped(RE::BSTriShape* shape)
{
    if (!s_enabled || shape == nullptr || shape->parent == nullptr) {
        return;
    }

    // The engine keeps every decal built on a shape in a BGSDecalNode next to it (a child of
    // the shape's own parent - found or created by the attach step); skinned nodes hold
    // decals on actors, never on land
    bool added = false;
    for (const auto& child : shape->parent->GetChildren()) {
        auto* const node = netimmerse_cast<RE::BGSDecalNode*>(child.get());
        if (node == nullptr || node->GetRuntimeData().isSkinned) {
            continue;
        }
        for (const auto& effect : node->GetRuntimeData().decals) {
            auto* const decal = netimmerse_cast<RE::BSTempEffectSimpleDecal*>(effect.get());
            if (decal == nullptr || targetOf(*decal) != shape || !s_queued.insert(decal).second) {
                continue;
            }
            s_queue.push_back(Pending {.decal = RE::NiPointer<RE::BSTempEffectSimpleDecal>(decal), .shape = shape});
            added = true;
        }
    }
    if (added) {
        scheduleDrain();
    }
}

void DecalReprojection::scheduleDrain()
{
    if (s_drainQueued) {
        return;
    }
    s_drainQueued = true;
    SKSE::GetTaskInterface()->AddTask([]() { drain(); });
}

void DecalReprojection::drain()
{
    s_drainQueued = false;

    const auto start = std::chrono::steady_clock::now();
    std::size_t rebuilt = 0;
    while (!s_queue.empty()) {
        const Pending pending = std::move(s_queue.front());
        s_queue.pop_front();
        s_queued.erase(pending.decal.get());

        // Anything that changed since the swap (cell unloaded, decal faded out) is simply
        // dropped: a detached decal is never drawn again, and a still-pending one builds
        // against the current mesh on its own
        auto& decal = *pending.decal;
        const bool inScene = pending.shape->parent != nullptr && decal.effect3D != nullptr
                          && decal.effect3D->parent != nullptr;
        if (inScene && targetOf(decal) == pending.shape && isSettled(decal) && rebuild(decal, *pending.shape)) {
            ++rebuilt;
        }

        if (std::chrono::steady_clock::now() - start >= K_FRAME_BUDGET) {
            break;
        }
    }

    if (rebuilt > 0) {
        spdlog::debug("Re-projected {} decals onto re-meshed terrain ({} still queued)", rebuilt, s_queue.size());
    }
    if (!s_queue.empty()) {
        scheduleDrain();
    }
}

auto DecalReprojection::rebuild(RE::BSTempEffectSimpleDecal& decal,
                                RE::BSTriShape& shape) -> bool
{
    // Only a plain shape can take the new buffers over; a decal with a second texture set
    // renders through a node holding two clones and keeps its old geometry
    const RE::NiPointer<RE::BSGeometry> attached = decal.effect3D;
    auto* const attachedShape = attached != nullptr ? attached->AsTriShape() : nullptr;
    if (attachedShape == nullptr || !hasNeutralTransform(shape)) {
        return false;
    }

    // Between builds every build pointer is null and the dedup array empty (the attach step
    // released them); anything else is a state this was not written for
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

    // The build appends to its counters instead of starting over
    *member<std::uint64_t>(decal, s_layout.counts) = 0;
    const auto state = decal.state;
    const bool built = s_initialize(&decal, &shape);

    // The build's scratch holds 512 vertices and it simply stops at the first triangle that
    // no longer fits, so a large decal on a fine mesh (512 units at level 3) comes out with a
    // piece missing. The counter survives the build: ending within one triangle's worth of the
    // cap means it may have stopped, and the old, complete geometry is the better outcome.
    const auto vertices = static_cast<int>(*member<std::int16_t>(decal, s_layout.counts));
    const bool complete = vertices < K_DECAL_VERTEX_CAP - K_MAX_PIECE_VERTICES;

    // Release what the build left behind exactly like the attach step after the first build
    // does: the release skips the work arrays while the scratch-released byte is set, and a
    // failed build can leave them allocated
    decal.unk55 = 0;
    s_releaseScratch(&decal);
    decal.unk55 = 1;
    decal.state = state;

    // On success the build replaced effect3D with a fresh, unattached shape; the attached one
    // stays the decal's geometry and only takes the fresh buffers over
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

    // Swap rather than copy: the fresh shape dies with the last reference above and releases
    // the old buffers through the engine's own destructor path
    const auto oldMesh = TerrainSubdivision::currentMesh(*attachedShape);
    TerrainSubdivision::setMesh(*attachedShape, TerrainSubdivision::currentMesh(*freshShape));
    TerrainSubdivision::setMesh(*freshShape, oldMesh);

    // New model bound: refresh the world bound up the chain, as the attach step does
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

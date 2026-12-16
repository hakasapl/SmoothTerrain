#include "DecalFix.hpp"

#include "ConfigLoader.hpp"
#include "HookUtil.hpp"
#include "Offsets.hpp"
#include "TerrainSubdivision.hpp"

#include "PCH.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>

using namespace SmoothTerrain;

namespace {

/**
 * @brief A throwaway copy of a shape that can state a different triangle count
 *
 * The collector takes its loop bound from the shape, and the real one must keep its count: the
 * renderer draws with it. Only ever passed to the collector, which reads plain members of it
 * (type, buffers, vertex layout, material, triangle count) and passes it to nothing else -
 * verified on 1.5.97, 1.6.1170, 1.7.99 and VR 1.4.15. A raw copy, neither constructed nor
 * destroyed, so no reference count is involved.
 */
class StandInShape {
public:
    explicit StandInShape(const RE::BSTriShape& shape)
    {
        std::memcpy(m_bytes.data(), &shape, REL::Module::IsVR() ? SIZE_VR : SIZE_FLAT);
    }

    [[nodiscard]] auto get() -> RE::BSTriShape* { return reinterpret_cast<RE::BSTriShape*>(m_bytes.data()); }

private:
    constexpr static std::size_t SIZE_FLAT = 0x160; /**< sizeof(BSTriShape) on SE and AE */
    constexpr static std::size_t SIZE_VR = 0x1A0; /**< sizeof(BSTriShape) on VR */

    alignas(std::max_align_t) std::array<std::byte, SIZE_VR> m_bytes {};
};

} // namespace

void DecalFix::install()
{
    // Nothing is subdivided in these cases, so every land quad still matches the engine's
    // shared index list (TerrainSubdivision::install already logged why)
    if (!Offsets::isRuntimeSupported() || ConfigLoader::getSubdivisions() <= 0) {
        return;
    }

    const std::uintptr_t collector = Offsets::K_DECAL_COLLECT_TRIANGLES.address();
    CollectHook::s_func = collector;

    // Two entry points reach the collector: the decal's own Initialize, and a helper that
    // resolves the target's geometry first and tail jumps into it. Scan windows generously
    // cover each of them on all three flavors (0xDC9 / 0x2D on 1.6.1170, 0x9E6 / 0x2D on
    // 1.5.97, 0xA05 / 0x2D on VR).
    struct CallerSpec {
        REL::RelocationID id;
        std::size_t window {};
        const char* name {};
    };
    const std::array<CallerSpec, 2> callers {
        CallerSpec {.id = Offsets::K_DECAL_INITIALIZE, .window = 0x1000, .name = "decal initialize"},
        CallerSpec {.id = Offsets::K_DECAL_COLLECT_FROM_OBJECT, .window = 0x40, .name = "decal collect helper"},
    };

    std::size_t patched = 0;
    for (const auto& caller : callers) {
        const auto sites
            = HookUtil::redirectBranches(caller.id.address(), caller.window, collector, CollectHook::thunk);
        for (const auto& site : sites) {
            spdlog::debug("Hooked the decal triangle collector call in {} at {:#x}", caller.name, site.address);
        }
        patched += sites.size();
    }
    if (patched == 0) {
        spdlog::error("No decal triangle collector call site found; decals on subdivided terrain "
                      "would render incorrectly and can crash the game - leaving the decal path vanilla");
        return;
    }

    // Second half of the fix: the getter the collector uses for landscape triangles
    const std::uintptr_t getter = Offsets::K_GET_LAND_INDEX_LIST.address();
    IndexListHook::s_func = getter;
    // Overshooting the collector's body is safe here: the getter has exactly one caller in the
    // whole executable on both flavors, so no branch outside it can match.
    constexpr std::size_t COLLECTOR_WINDOW = 0x800; /**< 0x436 on 1.6.1170, 0x69A on 1.5.97 */
    const auto getterSites = HookUtil::redirectBranches(collector, COLLECTOR_WINDOW, getter, IndexListHook::thunk);
    if (getterSites.empty()) {
        spdlog::error("No land index list call site found in the decal triangle collector ({:#x}); "
                      "decals on subdivided terrain stay broken",
                      collector);
        return;
    }

    s_installed = true;
    spdlog::info("Decal fix installed: {} collector call sites, {} index list call sites", patched, getterSites.size());
}

auto DecalFix::CollectHook::thunk(RE::BSTempEffectSimpleDecal* decal,
                                  RE::BSTriShape* shape) -> std::uintptr_t
{
    // Publish the list for the nested IndexListHook::thunk call and put back whatever was
    // there before, so a collection pass never leaks its list into an unrelated one
    const auto* const previous = s_indices;
    s_indices = landIndicesFor(shape);
    if (s_indices == nullptr) {
        setFittedMesh(*decal, nullptr);
        const auto result = s_func(decal, shape);
        s_indices = previous;
        return result;
    }

    // One of our quads: hand over only the triangles the decal can reach, see the class comment.
    // Everything is read from the one copy, so the list and the count always belong together
    StandInShape standIn(*shape);
    setFittedMesh(*decal, standIn.get()->GetGeometryRuntimeData().rendererData);
    const auto footprint = footprintOf(*decal);
    const auto indices
        = footprint.has_value() ? TerrainSubdivision::indicesInArea(*standIn.get(), *footprint) : std::nullopt;
    if (indices.has_value()) {
        constexpr std::size_t INDICES_PER_TRIANGLE = 3;
        s_indices = indices->data(); // never read when the count is zero
        standIn.get()->GetTrishapeRuntimeData().triangleCount
            = static_cast<std::uint16_t>(indices->size() / INDICES_PER_TRIANGLE);
        shape = standIn.get();
    }
    const auto result = s_func(decal, shape);
    s_indices = previous;
    return result;
}

auto DecalFix::IndexListHook::thunk() -> const std::uint16_t*
{
    // Outside a collection pass on one of our quads this is the engine's own getter
    const auto* const indices = CollectHook::s_indices;
    return indices != nullptr ? indices : s_func();
}

auto DecalFix::footprintOf(const RE::BSTempEffectSimpleDecal& decal) -> std::optional<TerrainSubdivision::Area>
{
    constexpr float OPPOSITE_TOLERANCE = 1.0e-4F; /**< Per component, on unit normals */
    constexpr float MIN_DETERMINANT = 0.5F; /**< 1 for three perpendicular unit normals */
    constexpr float MARGIN = 1.0F; /**< World units added on every side; far above the rounding errors */

    /**
     * @brief The slab between two opposing planes
     */
    struct Slab {
        RE::NiPoint3 normal;
        float low {}; /**< Nearest the slab reaches along its normal, from the decal's position */
        float high {}; /**< Farthest it reaches */
    };

    // Measured from the decal's position: that keeps the numbers as small as the box itself, where
    // the plane constants grow with its distance from the model's origin
    const auto base = reinterpret_cast<std::uintptr_t>(&decal) + Offsets::decalLayoutShift();
    const auto& origin = *reinterpret_cast<const RE::NiPoint3*>(base + Offsets::K_DECAL_POSITION);
    const auto* const planes = reinterpret_cast<const RE::NiPlane*>(base + Offsets::K_DECAL_PLANES);
    std::array<Slab, 3> slabs {};
    for (std::size_t axis = 0; axis < slabs.size(); ++axis) {
        const auto& lower = planes[axis * 2];
        const auto& upper = planes[(axis * 2) + 1];
        const auto mismatch = lower.normal + upper.normal;
        if (!(std::abs(mismatch.x) <= OPPOSITE_TOLERANCE && std::abs(mismatch.y) <= OPPOSITE_TOLERANCE
              && std::abs(mismatch.z) <= OPPOSITE_TOLERANCE)) {
            return std::nullopt;
        }
        slabs.at(axis) = Slab {.normal = lower.normal,
                               .low = lower.constant - lower.normal.Dot(origin),
                               .high = upper.normal.Dot(origin) - upper.constant};
    }

    // A point with the distances (d0, d1, d2) along the three normals is d0 * across[0] +
    // d1 * across[1] + d2 * across[2] away from the position; for perpendicular normals these
    // are the normals themselves
    const std::array<RE::NiPoint3, 3> cross {slabs[1].normal.Cross(slabs[2].normal),
                                             slabs[2].normal.Cross(slabs[0].normal),
                                             slabs[0].normal.Cross(slabs[1].normal)};
    const float determinant = slabs[0].normal.Dot(cross[0]);
    if (!(std::abs(determinant) >= MIN_DETERMINANT)) {
        return std::nullopt;
    }

    TerrainSubdivision::Area area {.minX = origin.x - MARGIN, .maxX = origin.x + MARGIN,
                                   .minY = origin.y - MARGIN, .maxY = origin.y + MARGIN};
    for (std::size_t axis = 0; axis < slabs.size(); ++axis) {
        const auto& slab = slabs.at(axis);
        if (!(slab.low <= slab.high)) {
            return std::nullopt;
        }
        const auto across = cross.at(axis) * (1.0F / determinant);
        area.minX += std::min(slab.low * across.x, slab.high * across.x);
        area.maxX += std::max(slab.low * across.x, slab.high * across.x);
        area.minY += std::min(slab.low * across.y, slab.high * across.y);
        area.maxY += std::max(slab.low * across.y, slab.high * across.y);
    }
    if (!std::isfinite(area.minX) || !std::isfinite(area.maxX) || !std::isfinite(area.minY)
        || !std::isfinite(area.maxY)) {
        return std::nullopt;
    }
    return area;
}

auto DecalFix::fittedMeshOf(const RE::BSTempEffectSimpleDecal& decal) -> const void*
{
    const std::lock_guard<std::mutex> lock(s_fittedMutex);
    const auto found = s_fittedMeshes.find(&decal);
    return found != s_fittedMeshes.end() ? found->second : nullptr;
}

void DecalFix::setFittedMesh(const RE::BSTempEffectSimpleDecal& decal,
                             const void* mesh)
{
    const std::lock_guard<std::mutex> lock(s_fittedMutex);
    if (mesh == nullptr) {
        s_fittedMeshes.erase(&decal);
        return;
    }
    if (s_fittedMeshes.size() >= K_MAX_FITTED_MESHES) {
        s_fittedMeshes.clear();
    }
    s_fittedMeshes.insert_or_assign(&decal, mesh);
}

auto DecalFix::landIndicesFor(RE::BSTriShape* shape) -> const std::uint16_t*
{
    // The collector ignores everything but plain tri shapes, so anything else can keep the
    // engine's list - it is never read
    if (shape == nullptr || shape->GetType() != RE::BSGeometry::Type::kTriShape) {
        return nullptr;
    }

    // A shape is recognized by its subdivided vertex / triangle counts rather than by
    // remembering the pointers we handed out: shapes are destroyed and their memory reused
    // all the time, and the counts identify the triangulation exactly.
    const auto& triShapeData = shape->GetTrishapeRuntimeData();
    const auto indices = TerrainSubdivision::findIndexData(triShapeData.vertexCount, triShapeData.triangleCount);
    return indices.empty() ? nullptr : indices.data();
}

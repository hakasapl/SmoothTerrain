#pragma once

#include "PCH.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace SmoothTerrain::Offsets {

/**
 * @brief Whether the running game's landscape offsets are known to this plugin
 *
 * @return bool True on SE (1.5.x), AE (1.6.x), and VR (1.4.15), the flavors whose IDs are verified
 */
[[nodiscard]] inline auto isRuntimeSupported() -> bool
{
    return REL::Module::IsSE() || REL::Module::IsAE() || REL::Module::IsVR();
}

/**
 * @brief BSTriShape* BuildQuadTriShape(TESObjectLAND::LoadedLandData* data, uint32_t quad)
 *
 * Builds one cell-quadrant landscape mesh: 289 vertices (17x17 grid, 128 unit spacing),
 * 512 triangles, named "Block (x, y)". Reads heights / normals / colors / texture blend
 * percents out of LoadedLandData and produces the final GPU vertex + index buffers.
 * 1.5.97: 0x25CBA0. 1.6.1170: 0x2AF3A0. VR 1.4.15: 0x26E050.
 */
constexpr REL::RelocationID K_BUILD_QUAD_TRISHAPE(18380,
                                                  18806);

/**
 * @brief Land geometry init: gets all four quads built and swapped into LoadedLandData::geom
 * on cell attach, then sets up multibounds / materials / collision.
 *
 * AE calls BuildQuadTriShape from here directly (its second call site); SE and VR have no
 * direct call and reach the builder through K_BUILD_LAND_QUADS instead, so there is nothing
 * to patch here on those flavors. 1.5.97: 0x2567F0. 1.6.1170: 0x2A8B00. VR 1.4.15: 0x267BA0.
 */
constexpr REL::RelocationID K_BUILD_LAND_GEOMETRY(18334,
                                                  18750);

/**
 * @brief Builds all four land quads and swaps them into LoadedLandData::geom (refcounting the
 * shapes, no collision). Holds a call site to BuildQuadTriShape on all three flavors - the
 * only one on SE and VR, where K_BUILD_LAND_GEOMETRY calls this instead of the builder.
 * 1.5.97: 0x25B710. 1.6.1170: 0x2ADBC0. VR 1.4.15: 0x26CB50.
 */
constexpr REL::RelocationID K_BUILD_LAND_QUADS(18369,
                                               18792);

/**
 * @brief BSGraphics::TriShape* CreateTriShapeRendererData(Renderer*, const void* vertexData,
 *          uint32_t sizeBytes, uint64_t vertexDesc, IndexBufferData* sharedIndexBuffer)
 *
 * Engine-allocates the 48-byte renderer data: creates the D3D11 vertex buffer, retains a
 * CPU copy of the vertex data (rawVertexData), stores the vertex descriptor, and AddRefs
 * the passed index buffer's D3D11 buffer into slot +8. The input vertex data is copied,
 * so the caller keeps ownership of its buffer. 1.5.97: 0xD6BD10. 1.6.1170: 0xE46170.
 * VR 1.4.15: 0xDBDA30.
 */
constexpr REL::RelocationID K_CREATE_TRISHAPE_DATA(75475,
                                                   77261);

/**
 * @brief Signature of the function K_CREATE_TRISHAPE_DATA points at
 */
using CreateTriShapeData_t = RE::BSGraphics::TriShape*(RE::BSGraphics::Renderer* renderer,
                                                       const void* vertexData,
                                                       std::uint32_t sizeBytes,
                                                       std::uint64_t vertexDesc,
                                                       void* indexBuffer);

/**
 * @brief IndexBufferData* CreateIndexBuffer(Renderer*, uint32_t indexCount, const uint16_t* indices)
 *
 * Engine-allocates a 16-byte {ID3D11Buffer*, refCount=1} wrapper holding an R16_UINT index
 * buffer of indexCount indices (data copied at creation). The vanilla 17x17 land grid keeps
 * one of these in a global and shares it between every land quad in the game; this plugin
 * does the same per subdivision level. 1.5.97: 0xD6DA10. 1.6.1170: 0xE47FE0.
 * VR 1.4.15: 0xDBF800.
 */
constexpr REL::RelocationID K_CREATE_INDEX_BUFFER(75503,
                                                  77294);

/**
 * @brief Signature of the function K_CREATE_INDEX_BUFFER points at
 */
using CreateIndexBuffer_t = void*(RE::BSGraphics::Renderer* renderer,
                                  std::uint32_t indexCount,
                                  const std::uint16_t* indices);

/**
 * @brief const uint16_t* GetLandIndexList()
 *
 * Returns the engine's one static landscape index list: 1536 indices (512 triangles) laid out
 * for the vanilla 17x17 grid, shared by every land quad in the game. Land shapes keep no CPU
 * side index data of their own, so the decal builder (K_DECAL_COLLECT_TRIANGLES) calls this
 * whenever it has to walk the triangles of a landscape material. All three flavors are the same
 * two instructions (load the global, return) with exactly one caller in the whole executable.
 * 1.5.97: 0x25A7C0. 1.6.1170: 0x2ACAC0. VR 1.4.15: 0x26BB70.
 */
constexpr REL::RelocationID K_GET_LAND_INDEX_LIST(18359,
                                                  18780);

/**
 * @brief Signature of the function K_GET_LAND_INDEX_LIST points at
 */
using GetLandIndexList_t = const std::uint16_t*();

/**
 * @brief BSTempEffectSimpleDecal triangle collection: clips the triangles of the geometry a
 * decal was placed on against the decal's box and accumulates the surviving pieces.
 *
 * Reads the vertex positions from the shape's rendererData->rawVertexData and the triangles
 * from either the shape's own CPU index data or, for landscape materials, from
 * K_GET_LAND_INDEX_LIST - always looping over the shape's own triangleCount.
 * 1.5.97: 0x44F6F0. 1.6.1170: 0x4ABD70. VR 1.4.15: 0x45F2D0.
 */
constexpr REL::RelocationID K_DECAL_COLLECT_TRIANGLES(29259,
                                                      30114);

/**
 * @brief Signature of the function K_DECAL_COLLECT_TRIANGLES points at
 */
using DecalCollectTriangles_t = std::uintptr_t(RE::BSTempEffectSimpleDecal* decal,
                                               RE::BSTriShape* shape);

/**
 * @brief BSTempEffectSimpleDecal::Initialize's implementation, which builds the decal's
 * planes and then calls K_DECAL_COLLECT_TRIANGLES for the geometry the decal sits on.
 * 1.5.97: 0x44DBF0. 1.6.1170: 0x4A9C70. VR 1.4.15: 0x45D7B0.
 */
constexpr REL::RelocationID K_DECAL_INITIALIZE(29251,
                                               30106);

/**
 * @brief Signature of the function K_DECAL_INITIALIZE points at
 *
 * Builds the decal's geometry against the given target and stores it in the decal's effect3D,
 * returning whether any triangles survived. The engine's own Initialize vfunc is a three-line
 * wrapper that passes the decal's stored target (all flavors verified).
 */
using DecalInitialize_t = bool(RE::BSTempEffectSimpleDecal* decal,
                               RE::NiAVObject* target);

/**
 * @brief Releases the scratch memory a BSTempEffectSimpleDecal build leaves behind
 *
 * Frees the five work arrays (skipped while the scratch-released byte at +0x55 is set), the
 * source-vertex remap table and the vertex dedup entries plus their array. The engine calls it
 * once from the attach step right after the first build - which then sets +0x55 - and again
 * from the destructor. SE's IDs for this class run one ahead of AE's here: 29246 is the
 * destructor, 29247 this function. VR's address library has no row for it, hence the raw
 * offset. All four flavors share the same first 31 bytes (see K_DECAL_RELEASE_SCRATCH_PROLOGUE).
 * 1.5.97: 0x44D8D0. 1.6.1170: 0x4A9950. 1.7.99: 0x4B0DC0. VR 1.4.15: 0x45D490.
 */
constexpr REL::VariantID K_DECAL_RELEASE_SCRATCH(29247,
                                                 30101,
                                                 0x45D490);

/**
 * @brief Signature of the function K_DECAL_RELEASE_SCRATCH points at
 */
using DecalReleaseScratch_t = void(RE::BSTempEffectSimpleDecal* decal);

/**
 * @brief The first bytes of K_DECAL_RELEASE_SCRATCH, identical on all four flavors
 *
 * Prologue through `cmp byte ptr [rcx+55h], r14b` (the scratch-released test). SE and AE
 * resolve a missing address-library ID silently to a neighboring function, so the target is
 * checked against these bytes before it is ever called.
 */
constexpr std::array<std::uint8_t, 31> K_DECAL_RELEASE_SCRATCH_PROLOGUE {
    0x48, 0x89, 0x7C, 0x24, 0x20, 0x41, 0x56, 0x48, 0x83, 0xEC, 0x20, 0x45, 0x33, 0xF6, 0x48, 0x89,
    0x5C, 0x24, 0x30, 0x48, 0x8B, 0xF9, 0x48, 0x89, 0x74, 0x24, 0x40, 0x44, 0x38, 0x71, 0x55};

/**
 * @brief How far BSTempEffectSimpleDecal's members from 0x68 on sit further back on this runtime
 *
 * VR has 0x18 more bytes somewhere between the state block (0x50 to 0x57, the same on all
 * flavors) and the decal's position, which moves everything from there on.
 */
[[nodiscard]] inline auto decalLayoutShift() -> std::size_t
{
    constexpr std::size_t VR_SHIFT = 0x18;
    return REL::Module::IsVR() ? VR_SHIFT : 0;
}

/**
 * @brief Offset of the decal's position in its target's model space (NiPoint3) on SE and AE, see
 * decalLayoutShift
 */
constexpr std::size_t K_DECAL_POSITION = 0x80;

/**
 * @brief Offset of the decal's six clip planes (NiPlane each) on SE and AE, see decalLayoutShift
 *
 * Opposing pairs in the target's model space: width, height, depth. K_DECAL_INITIALIZE writes
 * them before it collects triangles, and a point lies inside the decal's box when
 * normal.Dot(point) - constant >= 0 holds for all six.
 */
constexpr std::size_t K_DECAL_PLANES = 0x98;

/**
 * @brief void BGSDecalManager::Update(BGSDecalManager* this)
 *
 * The engine's own per-frame decal pass: builds and attaches the decals waiting for it. Runs
 * on the main thread, exactly once per frame, from K_MAIN_ON_IDLE - its only caller. VR's
 * address library has no row for it, hence the raw offset.
 * 1.5.97: 0x1AD900. 1.6.1170: 0x1F9EE0. 1.7.99: 0x1FF5E0. VR 1.4.15: 0x1BD690.
 */
constexpr REL::VariantID K_DECAL_MANAGER_UPDATE(15033,
                                                15207,
                                                0x1BD690);

/**
 * @brief Main::OnIdle, the body of the main loop: one call per frame
 *
 * Returns early (skipping the decal pass) only while Alt+Tab is held.
 * 1.5.97: 0x5B2FF0. 1.6.1170: 0x645EA0. 1.7.99: 0x658610. VR 1.4.15: 0x5BAB10.
 */
constexpr REL::RelocationID K_MAIN_ON_IDLE(35565,
                                           36564);

/**
 * @brief Small helper that resolves an NiAVObject's geometry and tail jumps into
 * K_DECAL_COLLECT_TRIANGLES; the collector's only other entry point.
 * 1.5.97: 0x44F6B0. 1.6.1170: 0x4ABD30. VR 1.4.15: 0x45F290.
 */
constexpr REL::RelocationID K_DECAL_COLLECT_FROM_OBJECT(29258,
                                                        30113);

/**
 * @brief Global pointer to the geometry buffer manager
 *
 * BSTriShape::~BSTriShape releases its rendererData through this manager's vfunc 5 (vtable
 * offset 0x28): manager->ReleaseRendererData(data). Calling the same path releases a
 * renderer data we replace, keeping alloc/free symmetric with the engine.
 * 1.5.97: 0x30136C0. 1.6.1170: 0x3274040. VR 1.4.15: 0x316BEC0.
 */
constexpr REL::RelocationID K_GEOMETRY_BUFFER_MANAGER(523950,
                                                      410530);

/**
 * @brief Signature of vfunc 5 (vtable offset 0x28) of the manager K_GEOMETRY_BUFFER_MANAGER points at
 */
using ReleaseRendererData_t = void (*)(void* manager,
                                       RE::BSGraphics::TriShape* rendererData);

} // namespace SmoothTerrain::Offsets

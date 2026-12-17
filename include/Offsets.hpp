#pragma once

#include "PCH.h"

#include <array>
#include <cstddef>
#include <cstdint>

// Addresses are listed as 1.5.97 / 1.6.1170 / 1.7.99 / VR 1.4.15 where known.
namespace SmoothTerrain::Offsets {

/**
 * @brief Whether this runtime's offsets are verified (SE, AE, VR)
 */
[[nodiscard]] inline auto isRuntimeSupported() -> bool
{
    return REL::Module::IsSE() || REL::Module::IsAE() || REL::Module::IsVR();
}

/**
 * @brief BSTriShape* BuildQuadTriShape(LoadedLandData*, uint32_t quad)
 *
 * Builds one 17x17-vertex land quadrant mesh. 0x25CBA0 / 0x2AF3A0 / - / 0x26E050.
 */
constexpr REL::RelocationID K_BUILD_QUAD_TRISHAPE(18380,
                                                  18806);

/**
 * @brief Land geometry init; calls BuildQuadTriShape directly on AE only (SE / VR go
 * through K_BUILD_LAND_QUADS). 0x2567F0 / 0x2A8B00 / - / 0x267BA0.
 */
constexpr REL::RelocationID K_BUILD_LAND_GEOMETRY(18334,
                                                  18750);

/**
 * @brief Builds all four land quads into LoadedLandData::geom; calls BuildQuadTriShape on
 * every runtime. 0x25B710 / 0x2ADBC0 / - / 0x26CB50.
 */
constexpr REL::RelocationID K_BUILD_LAND_QUADS(18369,
                                               18792);

/**
 * @brief Creates a shape's renderer data: copies the vertices into a new vertex buffer, keeps
 * a CPU copy (rawVertexData) and AddRefs the index buffer. 0xD6BD10 / 0xE46170 / - / 0xDBDA30.
 */
constexpr REL::RelocationID K_CREATE_TRISHAPE_DATA(75475,
                                                   77261);

using CreateTriShapeData_t = RE::BSGraphics::TriShape*(RE::BSGraphics::Renderer* renderer,
                                                       const void* vertexData,
                                                       std::uint32_t sizeBytes,
                                                       std::uint64_t vertexDesc,
                                                       void* indexBuffer);

/**
 * @brief Creates a 16-byte {ID3D11Buffer*, refCount} R16_UINT index buffer wrapper (data
 * copied). 0xD6DA10 / 0xE47FE0 / - / 0xDBF800.
 */
constexpr REL::RelocationID K_CREATE_INDEX_BUFFER(75503,
                                                  77294);

using CreateIndexBuffer_t = void*(RE::BSGraphics::Renderer* renderer,
                                  std::uint32_t indexCount,
                                  const std::uint16_t* indices);

/**
 * @brief Returns the engine's shared 17x17 land index list (1536 indices); called only by the
 * decal collector. 0x25A7C0 / 0x2ACAC0 / - / 0x26BB70.
 */
constexpr REL::RelocationID K_GET_LAND_INDEX_LIST(18359,
                                                  18780);

using GetLandIndexList_t = const std::uint16_t*();

/**
 * @brief Decal triangle collection: clips the target shape's triangles against the decal box
 *
 * Loops over the shape's own triangleCount; landscape triangles come from
 * K_GET_LAND_INDEX_LIST. 0x44F6F0 / 0x4ABD70 / - / 0x45F2D0.
 */
constexpr REL::RelocationID K_DECAL_COLLECT_TRIANGLES(29259,
                                                      30114);

using DecalCollectTriangles_t = std::uintptr_t(RE::BSTempEffectSimpleDecal* decal,
                                               RE::BSTriShape* shape);

/**
 * @brief BSTempEffectSimpleDecal::Initialize's body: sets up the planes, then collects
 * triangles. 0x44DBF0 / 0x4A9C70 / - / 0x45D7B0.
 */
constexpr REL::RelocationID K_DECAL_INITIALIZE(29251,
                                               30106);

/**
 * @brief Builds the decal against a target into its effect3D; true when any triangles survived
 */
using DecalInitialize_t = bool(RE::BSTempEffectSimpleDecal* decal,
                               RE::NiAVObject* target);

/**
 * @brief Frees the scratch memory a decal build leaves behind
 *
 * Skips the work arrays while the scratch-released byte (+0x55) is set. SE's id is 29247
 * (29246 is the destructor); VR has no address library row.
 * 0x44D8D0 / 0x4A9950 / 0x4B0DC0 / 0x45D490.
 */
constexpr REL::VariantID K_DECAL_RELEASE_SCRATCH(29247,
                                                 30101,
                                                 0x45D490);

using DecalReleaseScratch_t = void(RE::BSTempEffectSimpleDecal* decal);

/**
 * @brief First bytes of K_DECAL_RELEASE_SCRATCH on all runtimes, checked before calling it
 * (SE / AE resolve a missing id silently to a neighboring function)
 */
constexpr std::array<std::uint8_t, 31> K_DECAL_RELEASE_SCRATCH_PROLOGUE {
    0x48, 0x89, 0x7C, 0x24, 0x20, 0x41, 0x56, 0x48, 0x83, 0xEC, 0x20, 0x45, 0x33, 0xF6, 0x48, 0x89,
    0x5C, 0x24, 0x30, 0x48, 0x8B, 0xF9, 0x48, 0x89, 0x74, 0x24, 0x40, 0x44, 0x38, 0x71, 0x55};

/**
 * @brief Extra offset of BSTempEffectSimpleDecal members from 0x68 on (VR only)
 */
[[nodiscard]] inline auto decalLayoutShift() -> std::size_t
{
    constexpr std::size_t VR_SHIFT = 0x18;
    return REL::Module::IsVR() ? VR_SHIFT : 0;
}

/**
 * @brief Decal position in its target's model space (NiPoint3), before decalLayoutShift
 */
constexpr std::size_t K_DECAL_POSITION = 0x80;

/**
 * @brief Decal's six clip planes (NiPlane), before decalLayoutShift
 *
 * Opposing pairs in the target's model space; inside when normal.Dot(p) - constant >= 0 for all.
 */
constexpr std::size_t K_DECAL_PLANES = 0x98;

/**
 * @brief BGSDecalManager::Update, the per-frame decal pass (main thread, once per frame)
 *
 * VR has no address library row. 0x1AD900 / 0x1F9EE0 / 0x1FF5E0 / 0x1BD690.
 */
constexpr REL::VariantID K_DECAL_MANAGER_UPDATE(15033,
                                                15207,
                                                0x1BD690);

/**
 * @brief Main::OnIdle, once per frame; K_DECAL_MANAGER_UPDATE's only caller
 * (skips it while Alt+Tab is held). 0x5B2FF0 / 0x645EA0 / 0x658610 / 0x5BAB10.
 */
constexpr REL::RelocationID K_MAIN_ON_IDLE(35565,
                                           36564);

/**
 * @brief Helper that tail-jumps into K_DECAL_COLLECT_TRIANGLES; the collector's other entry.
 * 0x44F6B0 / 0x4ABD30 / - / 0x45F290.
 */
constexpr REL::RelocationID K_DECAL_COLLECT_FROM_OBJECT(29258,
                                                        30113);

/**
 * @brief Global geometry buffer manager; vfunc 5 (+0x28) releases renderer data, as
 * BSTriShape's destructor does. 0x30136C0 / 0x3274040 / - / 0x316BEC0.
 */
constexpr REL::RelocationID K_GEOMETRY_BUFFER_MANAGER(523950,
                                                      410530);

using ReleaseRendererData_t = void (*)(void* manager,
                                       RE::BSGraphics::TriShape* rendererData);

} // namespace SmoothTerrain::Offsets

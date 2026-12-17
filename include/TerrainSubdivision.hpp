#pragma once

#include "ConfigLoader.hpp"

#include "PCH.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace SmoothTerrain {

/**
 * @brief Builds subdivided versions of the engine's landscape quad meshes
 *
 * Hooks every call site of BuildQuadTriShape and registers each vanilla quad with
 * TerrainFalloff, which decides when a quad renders smoothed. Smoothed meshes keep every
 * original vertex bit-exact; new vertices follow a whole-cell Catmull-Rom height spline (with
 * limited upward overshoot, see limitedTangent) and bilinear attributes. Only the buffers
 * change - materials, collision and the scene graph are untouched.
 *
 * Border lines facing a coarser neighbor are pinned onto that neighbor's edge polyline (down
 * to the vanilla segments), so adjacent meshes never crack (see buildSmoothedMesh).
 */
class TerrainSubdivision {
public:
    /**
     * @brief Installs the call-site hooks; requires SKSE::AllocTrampoline
     */
    static void install();

    /**
     * @brief The index list of the subdivided quad with these counts, for DecalFix
     *
     * @return std::span<const std::uint16_t> 3 indices per triangle; empty when no level built
     *         so far matches
     */
    [[nodiscard]] static auto findIndexData(std::uint32_t vertexCount,
                                            std::uint32_t triangleCount) -> std::span<const std::uint16_t>;

    /**
     * @brief An axis-aligned ground area in a land quad's mesh-local X/Y
     */
    struct Area {
        float minX {};
        float maxX {};
        float minY {};
        float maxY {};

        [[nodiscard]] auto contains(const Area& other) const -> bool
        {
            return other.minX >= minX && other.maxX <= maxX && other.minY >= minY && other.maxY <= maxY;
        }
    };

    /**
     * @brief The part of a subdivided quad's index list whose grid cells cover an area
     *
     * Triangles keep their order from the full list.
     *
     * @return std::optional<std::vector<std::uint16_t>> 3 indices per triangle, empty when the
     *         area misses the quad; nullopt when the shape is not a subdivided quad
     */
    [[nodiscard]] static auto indicesInArea(const RE::BSTriShape& shape,
                                            const Area& area) -> std::optional<std::vector<std::uint16_t>>;

private:
    // Vanilla land mesh constants (same on 1.5.97 and 1.6.1170)
    constexpr static std::uint32_t K_QUAD_COUNT = 4; /**< SW, SE, NW, NE */
    constexpr static std::uint32_t K_COARSE_DIM = 17; /**< Verts per vanilla quad side */
    constexpr static std::uint32_t K_COARSE_VERTS = K_COARSE_DIM * K_COARSE_DIM;
    constexpr static std::uint32_t K_COARSE_TRIS = (K_COARSE_DIM - 1) * (K_COARSE_DIM - 1) * 2;
    constexpr static std::uint32_t K_CELL_DIM = (2 * (K_COARSE_DIM - 1)) + 1; /**< 33 verts per cell side */
    constexpr static float K_COARSE_STEP = 128.0F; /**< World units between original verts */
    constexpr static float K_QUAD_SIZE = static_cast<float>(K_COARSE_DIM - 1) * K_COARSE_STEP;
    constexpr static std::size_t K_VERTEX_STRIDE = 40;
    constexpr static std::size_t K_BLEND_LAYERS = 6;
    constexpr static std::size_t K_INDEX_DATA_SIZE = 16;
    constexpr static std::size_t K_INDICES_PER_GRID_CELL = 6;

    constexpr static float K_HALF = 0.5F;
    constexpr static float K_BYTE_MAX = 255.0F;
    constexpr static float K_UNIT_BYTE_SCALE = 127.5F; /**< Engine's (v + 1) * 127.5 byte encoding of [-1, 1] */
    constexpr static float K_RISE_TO_TANGENT = 27.0F / 8.0F; /**< World units of rise -> tangent slack */

    // IEEE 754 binary16 / binary32 layouts for halfToFloat and floatToHalf
    constexpr static std::uint32_t K_HALF_MANTISSA_BITS = 10;
    constexpr static std::uint32_t K_HALF_EXPONENT_BITS = 5;
    constexpr static std::int32_t K_HALF_EXPONENT_BIAS = 15;
    constexpr static std::uint32_t K_FLOAT_MANTISSA_BITS = 23;
    constexpr static std::uint32_t K_FLOAT_EXPONENT_BITS = 8;
    constexpr static std::int32_t K_FLOAT_EXPONENT_BIAS = 127;

    constexpr static std::uint32_t K_HALF_SIGN_MASK = 1U << (K_HALF_EXPONENT_BITS + K_HALF_MANTISSA_BITS);
    constexpr static std::uint32_t K_HALF_EXPONENT_MASK = (1U << K_HALF_EXPONENT_BITS) - 1U;
    constexpr static std::uint32_t K_HALF_MANTISSA_MASK = (1U << K_HALF_MANTISSA_BITS) - 1U;
    constexpr static std::uint32_t K_HALF_IMPLICIT_ONE = 1U << K_HALF_MANTISSA_BITS;
    constexpr static std::uint32_t K_HALF_INFINITY = K_HALF_EXPONENT_MASK << K_HALF_MANTISSA_BITS;
    constexpr static std::uint32_t K_HALF_VALUE_MASK = K_HALF_SIGN_MASK - 1U;
    constexpr static std::uint32_t K_SIGN_SHIFT
        = (K_FLOAT_EXPONENT_BITS + K_FLOAT_MANTISSA_BITS) - (K_HALF_EXPONENT_BITS + K_HALF_MANTISSA_BITS);
    constexpr static std::uint32_t K_MANTISSA_SHIFT = K_FLOAT_MANTISSA_BITS - K_HALF_MANTISSA_BITS;
    constexpr static std::uint32_t K_FLOAT_EXPONENT_ALL_ONES = ((1U << K_FLOAT_EXPONENT_BITS) - 1U)
        << K_FLOAT_MANTISSA_BITS;
    constexpr static std::uint32_t K_FLOAT_MANTISSA_MASK = (1U << K_FLOAT_MANTISSA_BITS) - 1U;
    constexpr static std::uint32_t K_FLOAT_IMPLICIT_ONE = 1U << K_FLOAT_MANTISSA_BITS;
    constexpr static std::uint32_t K_FLOAT_ABS_MASK = K_FLOAT_EXPONENT_ALL_ONES | K_FLOAT_MANTISSA_MASK;
    constexpr static std::int32_t K_BIAS_DELTA = K_FLOAT_EXPONENT_BIAS - K_HALF_EXPONENT_BIAS;

    /**
     * @brief The engine's landscape vertex (stride 40, desc 0x000BB0080765040A)
     */
#pragma pack(push, 1)
    struct LandVertex {
        float posX {}; /**< 00: quad-local X */
        float posY {}; /**< 04 */
        float posZ {}; /**< 08: height */
        float tangentXEnc {}; /**< 12: (tangent.x + 1) * 0.5 */
        std::uint16_t u {}; /**< 16: half float */
        std::uint16_t v {}; /**< 18: half float */
        std::array<std::uint8_t, 3> normal {}; /**< 20: biased bytes */
        std::uint8_t tangentYEnc {}; /**< 23: (tangent.y + 1) * 127.5 */
        std::array<std::uint8_t, 3> bitangent {}; /**< 24: (b + 1) * 127.5 */
        std::uint8_t tangentZEnc {}; /**< 27: (tangent.z + 1) * 127.5 */
        std::array<std::uint8_t, 4> color {}; /**< 28: RGBA */
        std::array<std::uint8_t, K_BLEND_LAYERS> blend {}; /**< 32: texture blend weights */
        std::array<std::uint8_t, 2> pad {}; /**< 38 */
    };
#pragma pack(pop)
    static_assert(sizeof(LandVertex) == K_VERTEX_STRIDE);

    /**
     * @brief The engine's 16-byte index buffer wrapper (from CreateIndexBuffer)
     */
    struct IndexBufferData {
        void* buffer; /**< 00: ID3D11Buffer* (R16_UINT) */
        volatile std::uint32_t refCount; /**< 08 */
        std::uint32_t pad0C; /**< 0C */
    };
    static_assert(sizeof(IndexBufferData) == K_INDEX_DATA_SIZE);

public:
    constexpr static float K_QUAD_WORLD_SIZE = 2048.0F; /**< World units per quad side; the falloff's unit */
    static_assert(K_QUAD_WORLD_SIZE == K_QUAD_SIZE,
                  "the public quad size must match the mesh constants");

    /**
     * @brief Render level of a quad's four border lines, named from the quad's side
     *
     * Equal to the build level = full spline; lower = pinned onto that level's polyline;
     * 0 = vanilla segments.
     */
    struct EdgeLevels {
        std::uint8_t west {};
        std::uint8_t east {};
        std::uint8_t south {};
        std::uint8_t north {};

        [[nodiscard]] auto operator==(const EdgeLevels&) const -> bool = default;
    };

    /**
     * @brief Where two same-level meshes of a quad that differ only in edge levels are identical
     *
     * Everything but the outermost grid-cell row along each changed border; unbounded toward
     * unchanged borders.
     */
    [[nodiscard]] static auto unchangedArea(std::uint32_t quad,
                                            int level,
                                            const EdgeLevels& before,
                                            const EdgeLevels& after) -> Area;

    /**
     * @brief An installable land mesh: renderer data plus the shape fields describing it
     *
     * Owns nothing by itself; release with releaseMesh unless installed on a shape.
     */
    struct MeshBuffers {
        RE::BSGraphics::TriShape* rendererData {};
        std::uint32_t vertexCount {};
        std::uint32_t triangleCount {};
        RE::NiPoint3 boundCenter;
        float boundRadius {};
    };

    /**
     * @brief Immutable build input captured from a vanilla quad; opaque outside this class
     */
    class QuadSnapshot {
    private:
        friend class TerrainSubdivision;

        std::array<LandVertex, K_COARSE_VERTS> coarse {}; /**< The vanilla vertices */
        std::array<std::array<float, K_CELL_DIM>, K_CELL_DIM> heights {}; /**< Whole-cell height grid */
        std::uint32_t quad {}; /**< 0-3 */
        std::uint64_t vertexDesc {};
    };

    /**
     * @brief Checks a shape is exactly the vanilla land builder's mesh; any thread
     *
     * @return std::optional<std::uint64_t> The vertex descriptor, or nullopt for any other
     *         layout (another mod got there first)
     */
    [[nodiscard]] static auto validateQuadLayout(RE::BSTriShape& shape) -> std::optional<std::uint64_t>;

    /**
     * @brief Copies a validated quad's vertices and its cell's height grid for a later build
     *
     * @param data The cell's land data (caller guarantees it is alive)
     * @param rawVertexData The vanilla CPU vertex copy
     * @param quad 0 = SW, 1 = SE, 2 = NW, 3 = NE
     * @param vertexDesc As returned by validateQuadLayout
     */
    [[nodiscard]] static auto snapshotQuad(const RE::TESObjectLAND::LoadedLandData& data,
                                           const void* rawVertexData,
                                           std::uint32_t quad,
                                           std::uint64_t vertexDesc) -> std::shared_ptr<const QuadSnapshot>;

    /**
     * @brief Builds smoothed GPU buffers from a snapshot; any thread, installs nothing
     *
     * Border vertices on a line whose edge level is below the build level are put on the
     * coarser side's polyline, sampled the same way the neighbor samples it, so shared edges
     * match bit for bit.
     *
     * @param level Subdivision level 1-3
     * @param edgeLevels Per-border level, each 0..level
     * @return std::optional<MeshBuffers> nullopt when the renderer refused the buffers
     */
    [[nodiscard]] static auto buildSmoothedMesh(const QuadSnapshot& snapshot,
                                                int level,
                                                const EdgeLevels& edgeLevels) -> std::optional<MeshBuffers>;

    /**
     * @brief The buffer set a shape renders with; main thread only
     */
    [[nodiscard]] static auto currentMesh(RE::BSTriShape& shape) -> MeshBuffers;

    /**
     * @brief Points a shape at another buffer set; main thread only
     *
     * Writes renderer data, counts and model bound only. The caller keeps ownership of the
     * previous set.
     */
    static void setMesh(RE::BSTriShape& shape,
                        const MeshBuffers& mesh);

    /**
     * @brief Releases a buffer set that no shape points at
     */
    static void releaseMesh(const MeshBuffers& mesh);

private:
    /**
     * @brief Call-site hook around BuildQuadTriShape
     */
    struct BuildQuadHook {
        static auto thunk(RE::TESObjectLAND::LoadedLandData* data,
                          std::uint32_t quad) -> RE::BSTriShape*;
        static inline REL::Relocation<decltype(thunk)> s_func;
    };

    static inline std::mutex s_indexBufferMutex; /**< Guards the index caches; land builds run off-thread */
    static inline std::array<IndexBufferData*, ConfigLoader::MAX_SUBDIVISIONS + 1>
        s_indexBuffers {}; /**< Shared index buffer per level (slot 0 unused) */
    static inline std::array<std::vector<std::uint16_t>, ConfigLoader::MAX_SUBDIVISIONS + 1>
        s_indexData {}; /**< CPU copy per level for the decal builder; never resized once filled */

public:
    TerrainSubdivision() = delete;

private:
    /**
     * @brief Assembles the 33x33 cell height grid from the four 17x17 quadrant grids
     *
     * Sampling the whole cell makes shared quad rows interpolate identically on both sides.
     *
     * @param grid Output, indexed [y][x]
     */
    static void buildCellHeightGrid(const RE::TESObjectLAND::LoadedLandData& data,
                                    std::array<std::array<float,
                                                          K_CELL_DIM>,
                                               K_CELL_DIM>& grid);

    /**
     * @brief Cell grid height with mirror extrapolation outside [0, 32]
     */
    static auto gridHeight(const std::array<std::array<float,
                                                       K_CELL_DIM>,
                                            K_CELL_DIM>& grid,
                           int x,
                           int y) -> float;

    /**
     * @brief Separable Catmull-Rom height at a fractional cell grid position
     *
     * Exact at grid points; on a grid line only that line's samples contribute, which keeps
     * quad and cell borders seam-free.
     *
     * @param maxRise Allowed rise above the four surrounding verts, split between the two passes
     */
    static auto sampleHeight(const std::array<std::array<float,
                                                         K_CELL_DIM>,
                                              K_CELL_DIM>& grid,
                             int cellX,
                             int cellY,
                             float fracX,
                             float fracY,
                             float maxRise) -> float;

    /**
     * @brief 1D Catmull-Rom between p1 (t=0) and p2 (t=1), tangents limited by limitedTangent
     */
    static auto catmullRom(float p0,
                           float p1,
                           float p2,
                           float p3,
                           float t,
                           float rise) -> float;

    /**
     * @brief Catmull-Rom tangent at a knot, limited against upward overshoot
     *
     * One-sided Fritsch-Carlson bound per tangent sign, loosened by `rise` world units. Only
     * rising past the knots can push terrain into statics, so dips stay unbounded. Depends on
     * this knot only, so the curve stays C1.
     */
    static auto limitedTangent(float prev,
                               float knot,
                               float next,
                               float rise) -> float;

    static auto lerp(float valA,
                     float valB,
                     float t) -> float;

    static auto bilerp(float v00,
                       float v10,
                       float v01,
                       float v11,
                       float fracX,
                       float fracY) -> float;

    /**
     * @brief Bilinear blend of four vertex records; unit vectors are renormalized
     *
     * Position is left for the caller to overwrite.
     */
    static auto lerpVertex(const LandVertex& c00,
                           const LandVertex& c10,
                           const LandVertex& c01,
                           const LandVertex& c11,
                           float fracX,
                           float fracY) -> LandVertex;

    /**
     * @brief World units between neighboring vertices at a level
     */
    static auto gridStep(int level) -> float;

    /**
     * @brief The shared engine index buffer for a level, created on first use
     *
     * @return IndexBufferData* nullptr when creation failed (not cached, so it is retried)
     */
    static auto getIndexBuffer(int level) -> IndexBufferData*;

    /**
     * @brief Index list for a level: the vanilla checkerboard triangulation on the finer grid
     */
    [[nodiscard]] static auto buildIndices(int level) -> std::vector<std::uint16_t>;

    /**
     * @brief Releases renderer data through the engine's geometry buffer manager
     */
    static void releaseRendererData(RE::BSGraphics::TriShape* rendererData);

    static auto halfToFloat(std::uint16_t half) -> float;

    /**
     * @brief binary32 -> binary16, round to nearest even like the engine
     */
    static auto floatToHalf(float value) -> std::uint16_t;

    static auto encodeUnitByte(float value) -> std::uint8_t;

    static auto decodeUnitByte(std::uint8_t value) -> float;

    /**
     * @brief Rounds and clamps an interpolated byte attribute
     */
    static auto roundByte(float value) -> std::uint8_t;
};

} // namespace SmoothTerrain

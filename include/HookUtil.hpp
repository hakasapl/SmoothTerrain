#pragma once

#include "PCH.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace SmoothTerrain::HookUtil {

/**
 * @brief A direct rel32 call or jump inside a function body
 */
struct DirectBranch {
    std::uintptr_t address {}; /**< Address of the opcode byte */
    bool isJump {}; /**< E9 (tail call) rather than E8 (call) */
};

/**
 * @brief Finds every direct rel32 call / jump to a target within a function
 *
 * Matches on the resolved target rather than a byte signature, so it survives game updates.
 *
 * @param fnStart Start of the function to scan
 * @param window Bytes to scan
 * @param target Branch target to match
 * @return std::vector<DirectBranch> Matches, in address order
 */
[[nodiscard]] auto findDirectBranches(std::uintptr_t fnStart,
                                      std::size_t window,
                                      std::uintptr_t target) -> std::vector<DirectBranch>;

/**
 * @brief Redirects every direct call / jump to a target within a function to a replacement
 *
 * Call-site patches leave the target itself free for other plugins to detour.
 *
 * @return std::vector<DirectBranch> The patched sites (empty when none were found)
 */
template <class F>
auto redirectBranches(std::uintptr_t fnStart,
                      std::size_t window,
                      std::uintptr_t target,
                      F replacement) -> std::vector<DirectBranch>
{
    constexpr std::size_t BRANCH_SIZE = 5; /**< Opcode byte plus rel32 */

    const auto sites = findDirectBranches(fnStart, window, target);
    auto& trampoline = SKSE::GetTrampoline();
    for (const auto& site : sites) {
        // A tail jump must stay a jump so the replacement returns to the patched function's caller
        if (site.isJump) {
            trampoline.write_branch<BRANCH_SIZE>(site.address, replacement);
        } else {
            trampoline.write_call<BRANCH_SIZE>(site.address, replacement);
        }
    }
    return sites;
}

} // namespace SmoothTerrain::HookUtil

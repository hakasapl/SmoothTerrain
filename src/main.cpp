#include "ConfigLoader.hpp"
#include "DecalFix.hpp"
#include "DecalReprojection.hpp"

#include "TerrainFalloff.hpp"
#include "TerrainSubdivision.hpp"

#include "PCH.h"

#include <spdlog/common.h>
#include <spdlog/logger.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/spdlog.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>

using namespace SmoothTerrain;
using namespace std::literals;

namespace {

constexpr std::size_t TRAMPOLINE_SIZE = 128; /**< 14 bytes per patched call site, at most six sites */

/**
 * @brief Logs to SKSE/<plugin>.log, flushing every message
 */
void setupLog()
{
    auto logsFolder = SKSE::log::log_directory();
    if (!logsFolder) {
        SKSE::stl::report_and_fail("SKSE log_directory not provided, logs disabled.");
    }

    auto logFilePath = *logsFolder / (std::string(PLUGIN_NAME) + ".log");
    auto fileLogger = std::make_shared<spdlog::sinks::basic_file_sink_mt>(logFilePath.string(), true);
    auto logger = std::make_shared<spdlog::logger>("log", std::move(fileLogger));

    spdlog::set_default_logger(std::move(logger));
    spdlog::set_level(spdlog::level::info);
    spdlog::flush_on(spdlog::level::info);
}

} // namespace

// SKSE 1.7.99+ refuses Address Library plugins without kVersionIndependentEx_AddressLibraryV5,
// which the SKSEPluginInfo macro cannot set, so the version data is declared directly. Older
// SKSE ignores the bit; SE / VR load through SKSEPlugin_Query instead.
SKSE_PLUGIN_VERSION = []() {
    SKSE::PluginVersionData data {};
    data.PluginVersion(REL::Version {0,
                                     1,
                                     0,
                                     0});
    data.PluginName("SmoothTerrain");
    data.AuthorName("hakasapl");
    data.UsesAddressLibrary();
    data.UsesNoStructs();
    // Explicit, in case CommonLib's default ever changes
    data.versionIndependenceEx |= SKSE::PluginVersionData::kVersionIndependentEx_AddressLibraryV5;
    return data;
}();

// SE (1.5.x) and VR SKSE load plugins through query/load
SKSE_EXPORT auto SKSEPlugin_Query(SKSE::QueryInterface* /*skse*/,
                                  SKSE::PluginInfo* pluginInfo) -> bool
{
    pluginInfo->infoVersion = SKSE::PluginInfo::kVersion;
    pluginInfo->name = SKSEPlugin_Version.GetPluginName().data();
    pluginInfo->version = static_cast<std::uint32_t>(SKSEPlugin_Version.GetPluginVersion().pack());
    return true;
}

SKSEPluginLoad(const SKSE::LoadInterface* skse)
{
    SKSE::Init(skse);
    setupLog();

    const auto version = REL::Module::get().version();
    spdlog::info("{} {} loading (runtime {})", PLUGIN_NAME, PLUGIN_VERSION, version.string("."));

    ConfigLoader::loadConfig();
    SKSE::AllocTrampoline(TRAMPOLINE_SIZE);
    TerrainSubdivision::install();
    TerrainFalloff::install();
    DecalFix::install();
    DecalReprojection::install(); // needs DecalFix's hooks in place

    // The falloff's event sinks need the game's event sources, which exist from kDataLoaded
    SKSE::GetMessagingInterface()->RegisterListener([](SKSE::MessagingInterface::Message* message) -> void {
        if (message != nullptr && message->type == SKSE::MessagingInterface::kDataLoaded) {
            TerrainFalloff::onDataLoaded();
        }
    });

    spdlog::info("{} loaded", PLUGIN_NAME);
    return true;
}

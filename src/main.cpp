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

constexpr std::size_t TRAMPOLINE_SIZE = 128; /**< Each patched call site needs 14 bytes; at most five sites today
                                                  (two builder plus three decal on AE, one builder site fewer on SE) */

/**
 * @brief Sets up the global log file for the plugin using spdlog
 */
void setupLog()
{
    // Resolve the SKSE log directory (Documents/My Games/.../SKSE)
    auto logsFolder = SKSE::log::log_directory();
    if (!logsFolder) {
        SKSE::stl::report_and_fail("SKSE log_directory not provided, logs disabled.");
    }

    // Create a truncating file sink named after the plugin and make it the default logger
    auto logFilePath = *logsFolder / (std::string(PLUGIN_NAME) + ".log");
    auto fileLogger = std::make_shared<spdlog::sinks::basic_file_sink_mt>(logFilePath.string(), true);
    auto logger = std::make_shared<spdlog::logger>("log", std::move(fileLogger));

    // Log everything and flush per message so crashes don't lose the tail of the log
    spdlog::set_default_logger(std::move(logger));
    spdlog::set_level(spdlog::level::info);
    spdlog::flush_on(spdlog::level::info);
}

} // namespace

//
// CommonLibSSE-NG / SKSE Exports
//

// SKSE on 1.7.99+ refuses to version-independent-load an Address Library plugin unless its
// version data carries kVersionIndependentEx_AddressLibraryV5, the "I can read the format 5
// database" declaration ("must be recompiled for new address library" otherwise). The
// SKSEPluginInfo macro cannot express that bit - its PluginDeclaration layout feeds
// StructCompatibility into the versionIndependenceEx dword - so the version data is declared
// directly; PluginVersionData defaults the flag in. Older SKSE builds apply no known-bit mask
// to versionIndependenceEx, so the extra bit is inert on 1.6.x, and SE / VR SKSE load through
// SKSEPlugin_Query below without reading this struct at all.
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
    // Explicit rather than inherited from PluginVersionData's default member initializer, so
    // a future CommonLib change to that default cannot silently drop the declaration
    data.versionIndependenceEx |= SKSE::PluginVersionData::kVersionIndependentEx_AddressLibraryV5;
    return data;
}();

// SE (1.5.x) and VR SKSE load plugins through the query/load pair instead of the version data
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

    // Read the INI once, then patch the land builder call sites while nothing is loading yet
    ConfigLoader::loadConfig();
    SKSE::AllocTrampoline(TRAMPOLINE_SIZE);
    TerrainSubdivision::install();
    TerrainFalloff::install();
    DecalFix::install();
    DecalReprojection::install(); // needs DecalFix's hooks in place

    // The falloff's cell sink needs the game's event sources, which only exist once the data
    // handler is up; SKSE announces that moment with kDataLoaded
    SKSE::GetMessagingInterface()->RegisterListener([](SKSE::MessagingInterface::Message* message) -> void {
        if (message != nullptr && message->type == SKSE::MessagingInterface::kDataLoaded) {
            TerrainFalloff::onDataLoaded();
        }
    });

    spdlog::info("{} loaded", PLUGIN_NAME);
    return true;
}

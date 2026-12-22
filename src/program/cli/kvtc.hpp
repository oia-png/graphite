#pragma once

namespace basalt::program::cli {

/// `basalt kvtc fit OUT MOMENTS... [--bits B] [--max-bits N] [--compare FILE] [--threads N]`: a KVTC calibration from
/// the moments a run gathered (docs/design/kvtc-native.md). CPU only.
int kvtc_subcommand(int argc, char** argv);

}  // namespace basalt::program::cli

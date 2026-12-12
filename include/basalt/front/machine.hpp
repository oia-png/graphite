// include/basalt/front/machine.hpp - the machine's readings for the native front's /v1/status (what
// serve/util/telemetry.py gives the Python front): the main card's name, memory, load, temperature and power from
// NVML (the driver's management library, loaded at run time; none on a machine without it), and the RAM in use.
#pragma once

#include <string>

namespace basalt::front {

struct GpuReading {
    bool ok = false;
    std::string name;
    double used_mib = 0, total_mib = 0;
    int util_pct = -1, temp_c = -1;   ///< -1: not read
    double power_w = -1;
};

/// Card `index` as nvidia-smi numbers it.
GpuReading read_gpu(int index);

/// The RAM in use and in all, in GiB; false when the system does not say.
bool read_ram(double& used_gib, double& total_gib);

}  // namespace basalt::front

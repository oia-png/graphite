// src/front/machine.cpp - the machine's readings for /v1/status (include/basalt/front/machine.hpp).
#include "basalt/front/machine.hpp"

#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdint>
#include <mutex>

namespace basalt::front {
namespace {

// NVML, opened and initialised once for the server's life (its calls are thread safe)
struct Nvml {
    platform::DynLib lib;
    bool ok = false;
    int (*handle)(unsigned, void**) = nullptr;
    int (*name)(void*, char*, unsigned) = nullptr;
    int (*memory)(void*, void*) = nullptr;
    int (*util)(void*, void*) = nullptr;
    int (*temp)(void*, int, unsigned*) = nullptr;
    int (*power)(void*, unsigned*) = nullptr;
};

Nvml& nvml() {
    static Nvml n;
    static std::once_flag once;
    std::call_once(once, [] {
        n.lib = platform::DynLib::open_nvml();
        if (!n.lib) return;
        const auto init = n.lib.sym<int (*)()>("nvmlInit_v2");
        n.handle = n.lib.sym<int (*)(unsigned, void**)>("nvmlDeviceGetHandleByIndex_v2");
        n.name = n.lib.sym<int (*)(void*, char*, unsigned)>("nvmlDeviceGetName");
        n.memory = n.lib.sym<int (*)(void*, void*)>("nvmlDeviceGetMemoryInfo");
        n.util = n.lib.sym<int (*)(void*, void*)>("nvmlDeviceGetUtilizationRates");
        n.temp = n.lib.sym<int (*)(void*, int, unsigned*)>("nvmlDeviceGetTemperature");
        n.power = n.lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetPowerUsage");
        n.ok = init && n.handle && n.name && n.memory && init() == 0;
    });
    return n;
}

}  // namespace

GpuReading read_gpu(int index) {
    GpuReading g;
    Nvml& n = nvml();
    void* dev = nullptr;
    if (!n.ok || index < 0 || n.handle((unsigned) index, &dev) != 0) return g;
    char name[96] = {};
    if (n.name(dev, name, sizeof name) != 0) return g;
    struct { unsigned long long total, free, used; } mem{};
    if (n.memory(dev, &mem) != 0) return g;
    g.ok = true;
    g.name = name;
    g.used_mib = (double) mem.used / (1 << 20);
    g.total_mib = (double) mem.total / (1 << 20);
    struct { unsigned gpu, memory; } u{};
    if (n.util && n.util(dev, &u) == 0) g.util_pct = (int) u.gpu;
    unsigned t = 0, mw = 0;
    if (n.temp && n.temp(dev, 0, &t) == 0) g.temp_c = (int) t;   // NVML_TEMPERATURE_GPU
    if (n.power && n.power(dev, &mw) == 0) g.power_w = mw / 1000.0;
    return g;
}

bool read_ram(double& used_gib, double& total_gib) {
    const uint64_t total = platform::total_physical_memory(), avail = platform::available_memory();
    if (total == 0) return false;
    total_gib = (double) total / (1ull << 30);
    used_gib = (double) (total - std::min(total, avail)) / (1ull << 30);
    return true;
}

}  // namespace basalt::front

// include/halo/program/auto_plan.hpp - the start-up picks for the settings the user left out. One pure function from
// plain values; the engine reads the machine, fills AutoInputs, and applies the AutoPlan.
#pragma once

#include "halo/core/ram_load.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace halo::program {

enum class AutoAffinity { All, Auto, PCores };

/// Which settings the user set (config file or command line), and the values they gave.
struct AutoGiven {
    bool resident = false;
    bool pool_affinity = false;
    bool pool_workers = false;
    double resident_gb = 0;               ///< GiB
    AutoAffinity pool_affinity_value = AutoAffinity::All;
    int pool_workers_value = 0;
};

struct AutoInputs {
    uint64_t ram_total = 0;               ///< bytes
    uint64_t ram_available = 0;           ///< bytes
    // CPU topology: worker_cores = cores left for pool workers once the host thread has its own.
    int worker_cores = 1;
    int p_cores = 0;
    int e_cores = 0;
    bool hybrid = false;
    double cpu_quota = 0;                 ///< cgroup CPU quota in CPUs, 0 = none
    // Pack sizes in bytes.
    uint64_t complement_full = 0;         ///< experts the GPU tier does not hold
    uint64_t extra_full = 0;              ///< optional copies beside complement_full (lent slots, adapt spares): kept as far as RAM allows
    uint64_t floor_bytes = 0;             ///< RAM that stays free beside the copy: the reserve and the driver's tracking of its pages
    halo::core::FileCache file_cache;   ///< what experts left in the file need of the OS file cache, kept free beside the floor
    AutoGiven given;
};

enum class AutoSource { Auto, Given };

struct AutoPlan {
    double resident_gb = 0;               ///< GiB of experts held in RAM
    uint64_t resident_bytes = 0;          ///< the same in bytes, exact: what the RAM copy is sized by
    AutoAffinity pool_affinity = AutoAffinity::All;
    int pool_workers = 1;
    AutoSource resident_src = AutoSource::Auto;
    AutoSource pool_affinity_src = AutoSource::Auto;
    AutoSource pool_workers_src = AutoSource::Auto;
};

/// The pool size used when no worker count is given.
inline int auto_pool_workers(const AutoInputs& in, AutoAffinity affinity) {
    int n = in.worker_cores;
    if (in.hybrid && affinity != AutoAffinity::All) {
        // The P-cores but the host's. The auto affinity adds half the E-cores: they run the expert kernels slower,
        // but a layer's CPU share is split into many small tasks, so each one still shortens it.
        n = (std::max)(1, in.p_cores - 1);
        if (affinity == AutoAffinity::Auto) n += in.e_cores / 2;
    }
    // A CPU quota throttles the whole group once spent: the workers and the host thread together must fit it.
    if (in.cpu_quota > 0) {
        const int fit = (std::max)(1, (int) in.cpu_quota - 1);
        if (fit < n) n = fit;
    }
    return (std::max)(1, n);
}

AutoPlan choose_auto(const AutoInputs& in);

const char* auto_affinity_name(AutoAffinity a);

/// "auto flags: resident 51.2 GB, pool-affinity all, pool-workers 15", only the auto-picked keys;
/// empty when none was.
std::string auto_flags_line(const AutoPlan& plan);

}  // namespace halo::program

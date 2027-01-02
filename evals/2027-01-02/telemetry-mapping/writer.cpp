#include "halo/core/telemetry_shm.hpp"

#include <cstdio>

int main(int argc, char** argv) {
    using namespace halo::core;
    if (argc != 2) return 2;
    auto* page = telem_map(argv[1], true);
    if (!page) return 1;
    HaloTelemScalars scalars{};
    scalars.n_layers = 2;
    scalars.n_experts = 2;
    const int32_t live[] = {0, -1, 3, 5};
    const int32_t prior[] = {0, -1, -1, 5};
    HaloTelemArrays arrays{};
    arrays.host_res = live;
    arrays.res_at_start = prior;
    arrays.n_cells = 4;
    telem_write(*page, scalars, arrays);
    std::puts("ready");
    std::fflush(stdout);
    const bool ok = std::getchar() == 'x' && telem_viewer_load(page->header) == 987654;
    telem_unmap(page);
    return ok ? 0 : 1;
}

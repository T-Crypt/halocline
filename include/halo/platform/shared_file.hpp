#pragma once

#include <cstddef>

namespace halo::platform {

/// Map the first `bytes` of a regular file for shared reads and writes. Return nullptr on failure.
/// Only `create` permits creation or extension. `extended` indicates that the mapping includes new bytes.
void* map_shared_file(const char* path, size_t bytes, bool create, bool& extended);
void unmap_shared_file(void* ptr, size_t bytes);

}  // namespace halo::platform

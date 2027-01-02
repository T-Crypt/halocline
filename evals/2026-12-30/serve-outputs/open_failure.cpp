// Link with -Wl,--wrap=fdopen to isolate failure after open and before the first write.
#include "halo/platform/file.hpp"

#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <string>

namespace {
int captured = -1;
}

extern "C" std::FILE* __wrap_fdopen(int fd, const char*) {
    captured = fd;
    errno = ENOMEM;
    return nullptr;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string path = std::string(argv[1]) + "/existing";
    const int original = halo::platform::open_write_utf8(path);
    if (original < 0 || !halo::platform::pwrite_all(original, "old", 3, 0)) return 2;
    halo::platform::close_fd(original);
    if (halo::platform::open_file_utf8(path, "wb") || captured < 0 || errno != ENOMEM) return 2;
    if (fcntl(captured, F_GETFD) != -1 || errno != EBADF) return 3;
    char bytes[3];
    const int fd = halo::platform::open_fd_utf8(path);
    const bool ok = fd >= 0 && halo::platform::pread_all(fd, bytes, sizeof bytes, 0) && std::string(bytes, 3) == "old";
    halo::platform::close_fd(fd);
    std::puts(ok ? "PASS: preserved the old file and closed the descriptor" : "FAIL: output truncated before fdopen");
    return ok ? 0 : 1;
}

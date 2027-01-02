// tests/platform/file_write_test.cpp - the file seam's writes and directory calls: create, write at offsets, flush,
// read back, list with sizes and write times, replace by rename, touch, remove, nested directories and free space, on a
// directory with a non-ASCII name (the bytes must reach the OS as UTF-8 on both platforms); where files have modes, the
// new directories and files are owner-only and an existing directory keeps its mode. CPU only.
#include "halo/platform/direct_file.hpp"
#include "halo/platform/file.hpp"
#include "halo/platform/system.hpp"

#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("file_write %-48s -> %s\n", what, ok ? "ok" : "FAILED");
    failures |= !ok;
}

// the permission bits of `path`, or -1
int mode_of(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 ? (int) (st.st_mode & 0777) : -1;
}

const halo::platform::DirFile* find(const std::vector<halo::platform::DirFile>& files, const std::string& name) {
    for (const auto& f : files)
        if (f.name == name) return &f;
    return nullptr;
}
}  // namespace

int main() {
    using namespace halo::platform;
    {   // temp_dir follows an absolute, existing $TMPDIR and falls back to /tmp otherwise
        const char* was = std::getenv("TMPDIR");
        const std::string saved = was ? was : "";
        ::setenv("TMPDIR", "/usr/", 1);
        check(temp_dir() == "/usr", "temp_dir takes $TMPDIR, no trailing slash");
        ::setenv("TMPDIR", "relative/dir", 1);
        check(temp_dir() == "/tmp", "temp_dir refuses a relative $TMPDIR");
        ::setenv("TMPDIR", "/nonexistent-halo-tmpdir", 1);
        check(temp_dir() == "/tmp", "temp_dir refuses a missing $TMPDIR");
        ::unsetenv("TMPDIR");
        check(temp_dir() == "/tmp", "temp_dir is /tmp without $TMPDIR");
        if (was) ::setenv("TMPDIR", saved.c_str(), 1);
    }
    const std::string dir = temp_dir() + "/halo-file-write-" + std::to_string((long long) process_id()) +
                            "/\xc3\xa9-\xe6\x97\xa5";   // é-日 under a fresh parent
    ::umask(022);
    check(make_dirs(dir), "nested directories are made");
    check(make_dirs(dir), "making them again is fine");
    const std::string parent = dir.substr(0, dir.rfind('/'));
    check(mode_of(dir) == 0700 && mode_of(parent) == 0700, "new directories are owner-only");
    ::chmod(parent.c_str(), 0755);
    check(make_dirs(dir + "/x") && mode_of(parent) == 0755 && mode_of(dir + "/x") == 0700,
          "an existing directory keeps its mode");
    remove_file(dir + "/x");

    const std::string a = dir + "/a.bin", b = dir + "/b.bin";
    std::vector<uint8_t> data(3 * 4096);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) (i * 7 + 1);
    int fd = open_write_utf8(a);
    check(fd >= 0, "a file is created for writing");
    check(pwrite_all(fd, data.data() + 4096, 8192, 4096) && pwrite_all(fd, data.data(), 4096, 0),
          "writes land at their offsets, out of order");
    check(sync_fd(fd), "the writes are flushed to the device");
    close_fd(fd);
    uint64_t size = 0;
    check(file_size(a, size) && size == data.size(), "the file has the bytes written");
    std::vector<uint8_t> back(data.size());
    fd = open_fd_utf8(a);
    check(fd >= 0 && pread_all(fd, back.data(), back.size(), 0) && back == data, "they read back the same");
    close_fd(fd);

    fd = open_write_utf8(b);
    check(fd >= 0 && pwrite_all(fd, data.data(), 100, 0), "a second file");
    close_fd(fd);
    check(mode_of(a) == 0600 && mode_of(b) == 0600, "written files are owner-only");
    const std::string stream = dir + "/stream";
    const auto put = [&](const char* mode, char byte) {
        std::FILE* file = open_file_utf8(stream, mode);
        if (!file) return false;
        const bool ok = std::fputc(byte, file) == byte;
        return std::fclose(file) == 0 && ok;
    };
    ::umask(0);
    check(put("wb", 'A') && mode_of(stream) == 0600, "new binary output is private even with umask zero");
    check(put("a", 'B') && put("ab", 'C'), "text and binary append");
    char bytes[3] = {};
    fd = open_fd_utf8(stream);
    check(fd >= 0 && pread_all(fd, bytes, sizeof bytes, 0) && std::memcmp(bytes, "ABC", 3) == 0,
          "append preserves the previous contents");
    close_fd(fd);
    check(put("wb", 'D') && file_size(stream, size) && size == 1, "binary output truncates the old file");
    check(remove_file(stream) && put("a", 'E') && mode_of(stream) == 0600, "new append log is private");
    check(remove_file(stream) && put("ab", 'F') && mode_of(stream) == 0600, "new binary append log is private");
    remove_file(stream);
    check(!open_file_utf8(dir, "wb"), "opening a directory for output fails");
    ::umask(022);
    std::vector<DirFile> files;
    check(list_files(dir, files) && files.size() == 2 && find(files, "a.bin") && find(files, "b.bin") &&
              find(files, "a.bin")->bytes == data.size() && find(files, "b.bin")->bytes == 100,
          "the listing names both with their sizes");
    const int64_t now = file_time_now();
    check(find(files, "a.bin") && now - find(files, "a.bin")->mtime >= -2 && now - find(files, "a.bin")->mtime < 600,
          "a write time is on the listing's clock");

    check(rename_replace(b, a), "a rename replaces the file there");
    check(list_files(dir, files) && files.size() == 1 && find(files, "a.bin") && find(files, "a.bin")->bytes == 100,
          "the replaced file has the moved bytes");
    check(touch_file(a), "a file is touched");
    check(disk_free_bytes(dir) > 0, "the volume reports free space");
    check(remove_file(a) && !file_size(a, size), "a file is removed");
    check(list_files(dir, files) && files.empty(), "the directory is empty again");

    const int direct = open_write_unbuffered(dir + "/c.bin");
    if (direct >= 0) {   // where the platform offers unbuffered writes: aligned buffer, offset and count
        void* buf = DirectFile::alloc_aligned(8192);
        if (buf != nullptr) {
            std::memset(buf, 0x5a, 8192);
            check(pwrite_all(direct, buf, 8192, 4096) && sync_fd(direct), "unbuffered aligned writes");
            DirectFile::free_aligned(buf);
        }
        close_fd(direct);
        check(mode_of(dir + "/c.bin") == 0600, "an unbuffered file is owner-only");
        remove_file(dir + "/c.bin");
    }
    remove_file(dir);
    remove_file(dir.substr(0, dir.rfind('/')));
    std::printf("file_write: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}

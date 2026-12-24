// include/basalt/platform/direct_file.hpp - unbuffered asynchronous file reads.
//
// The n-gram table (26.8 GiB) stays on the SSD and out of the process's memory. A memory map cannot promise that;
// a positional read can. Linux reads it with O_DIRECT preads issued from a thread pool (submit only queues), so
// many reads are in flight and the OS file cache never holds it. Windows reads the same file with overlapped reads
// completed through an I/O completion port, with FILE_FLAG_NO_BUFFERING unless `open` is told the file is mapped
// elsewhere; the queue of reads is the same either way.
//
// Contract of every read: offset, length and buffer address are multiples of `alignment()` (4096 here).
// Reads past end of file return the bytes that exist; `Completion::bytes` says how many.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::platform {

struct Completion {
    uint64_t tag = 0;       ///< the caller's tag from `submit`
    uint32_t bytes = 0;     ///< bytes transferred (short only at end of file)
    bool ok = false;
    uint32_t os_error = 0;  ///< platform error code (GetLastError / NTSTATUS on Windows, errno on POSIX)
};

struct ReadRequest {
    uint64_t offset = 0;
    void* buffer = nullptr;
    uint32_t length = 0;
    uint64_t tag = 0;
};

/// Human-readable message for a platform error code stored in `Completion::os_error`.
std::string os_error_text(uint32_t code);

class DirectFile {
public:
    DirectFile();
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    /// `workers` is 0 for the platform default, or 1..256 issuing threads. On Linux, if the file system rejects
    /// `O_DIRECT` with `EINVAL` (such as `tmpfs`, `FUSE`, or some `ZFS`/`overlayfs` mounts), `open` falls back to
    /// buffered reads and `bypasses_cache()` returns false.
    /// `mapped_elsewhere`: the process also maps the file or reads it through the file cache. Windows then reads it
    /// through the file cache too, because NTFS runs the unbuffered reads of a file that has a mapped view or cached
    /// reads one at a time; Linux still prefers `O_DIRECT` when the file system supports it. The alignment contract
    /// does not change.
    bool open(const std::string& path, std::string& err, int workers = 0, bool mapped_elsewhere = false);
    /// Creates or truncates a read-write backing file for aligned async reads (`submit`/`wait`) and aligned
    /// synchronous positional I/O (`read_all`/`write_all`). Uses direct I/O when supported, falling back to buffered
    /// I/O (`bypasses_cache() == false`) if the filesystem rejects it.  The file is marked sparse where the platform
    /// supports it, so a high-offset write costs no allocated space until it is touched.
    bool create_rw(const std::string& path, std::string& err, int workers = 0);
    /// Like `create_rw`, but fails when `path` already exists: the caller then knows it did not create the file and
    /// must never remove it on a later failure.  On Windows the file also carries FILE_FLAG_DELETE_ON_CLOSE, so the
    /// OS removes it when the last handle closes - a killed engine leaves no scratch KV behind.
    bool create_rw_exclusive(const std::string& path, std::string& err, int workers = 0);
    void close();
    bool is_open() const;
    /// Whether the open file is read around the file cache. False for `mapped_elsewhere` on Windows, or when Linux
    /// fell back to buffered reads after `O_DIRECT` returned `EINVAL`.
    bool bypasses_cache() const;
    uint64_t size() const;
    static constexpr uint32_t alignment() { return 4096; }

    /// Queue one read. Returns false (and sets `err`) if the request could not be queued; a queued request
    /// always produces exactly one completion.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err);

    /// Queue `count` reads in one batch (returns number accepted).
    size_t submit_batch(const ReadRequest* reqs, size_t count, std::string& err);

    /// Synchronously write `length` bytes at `offset`. `offset`, `length` and `buffer` must be multiples of
    /// `alignment()` and `length > 0`. Fails if not opened via `create_rw`, unaligned, or on short/failed write.
    bool write_all(uint64_t offset, const void* buffer, uint64_t length, std::string& err);

    /// Synchronously read `length` bytes at `offset`. `offset`, `length` and `buffer` must be multiples of
    /// `alignment()` and `length > 0`. Fails on short read / EOF or any OS error.
    bool read_all(uint64_t offset, void* buffer, uint64_t length, std::string& err);

    /// Resizes an open writable backing file (including an unlinked POSIX fd or Windows delete-on-close handle).
    bool truncate(uint64_t bytes, std::string& err);

    /// Wait for up to `max` completions; returns how many were written to `out`. `timeout_ms` < 0 waits
    /// forever; 0 polls. A `wake()` shows up as one completion with tag `WAKE_TAG`.
    int wait(Completion* out, int max, int timeout_ms);

    /// Make a thread blocked in `wait` return (thread-safe). Hands it newly queued work.
    static constexpr uint64_t WAKE_TAG = ~0ull;
    void wake();

    /// Allocation helpers for aligned read buffers (page-aligned, never touched by the cache manager).
    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    bool finish_open(const std::string& path, std::string& err, int workers);
    bool create_rw_body(const std::string& path, std::string& err, int workers, bool exclusive);
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Monotonic time in microseconds, for latency accounting.
double now_us();

}  // namespace basalt::platform

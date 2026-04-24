#ifndef LATTICE_ARENA_HPP
#define LATTICE_ARENA_HPP

#include <cstddef>

#include "span.hpp"

namespace lattice {

/*
 * Bump allocator backed by a single mmap'd region. No individual frees;
 * call reset() to reclaim all memory at once.
 */
class Arena {
public:
    explicit Arena(std::size_t capacity);
    ~Arena();

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    Arena(Arena&&) noexcept;
    Arena& operator=(Arena&&) noexcept;

    template <typename T>
    T* alloc(std::size_t count = 1) {
        void* ptr = alloc_bytes(count * sizeof(T), alignof(T));
        return static_cast<T*>(ptr);
    }

    template <typename T>
    Span<T> alloc_span(std::size_t count) {
        return {alloc<T>(count), count};
    }

    void reset() noexcept;

    /* --- Observers --- */

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t used() const noexcept { return offset_; }
    std::size_t available() const noexcept { return capacity_ - offset_; }

private:
    void* alloc_bytes(std::size_t size, std::size_t alignment);

    std::byte* base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t offset_ = 0;
};

}  // namespace lattice

#endif  // LATTICE_ARENA_HPP

#include "arena.hpp"

#include <stdexcept>
#include <sys/mman.h>

namespace lattice {

Arena::Arena(std::size_t capacity) : capacity_(capacity) {
    void* ptr = mmap(nullptr, capacity, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED)
        throw std::runtime_error("Arena: mmap failed");
    base_ = static_cast<std::byte*>(ptr);
}

Arena::~Arena() {
    if (base_)
        munmap(base_, capacity_);
}

Arena::Arena(Arena&& other) noexcept
    : base_(other.base_), capacity_(other.capacity_), offset_(other.offset_) {
    other.base_ = nullptr;
    other.capacity_ = 0;
    other.offset_ = 0;
}

Arena& Arena::operator=(Arena&& other) noexcept {
    if (this != &other) {
        if (base_)
            munmap(base_, capacity_);
        base_ = other.base_;
        capacity_ = other.capacity_;
        offset_ = other.offset_;
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
    }
    return *this;
}

void* Arena::alloc_bytes(std::size_t size, std::size_t alignment) {
    // Round up offset to next multiple of alignment
    std::size_t aligned_offset = (offset_ + alignment - 1) & ~(alignment - 1);
    if (aligned_offset + size > capacity_)
        throw std::runtime_error("Arena: out of memory");
    void* ptr = base_ + aligned_offset;
    offset_ = aligned_offset + size;
    return ptr;
}

void Arena::reset() noexcept {
    offset_ = 0;
}

}  // namespace lattice

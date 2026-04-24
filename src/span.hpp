#ifndef LATTICE_SPAN_HPP
#define LATTICE_SPAN_HPP

#include <cstddef>
#include <stdexcept>

namespace lattice {

/*
 * Custom, partial implementation of std::span<T>
 */
template <typename T>
class Span {
public:
    constexpr Span() noexcept = default;
    constexpr Span(T *data, std::size_t size) noexcept : data_(data), size_(size) {}

    /* --- Observers --- */
    constexpr std::size_t size() const noexcept { return size_; }
    constexpr bool empty() const noexcept { return size_ == 0; }

    /* --- Element Access --- */
    constexpr T* data() const noexcept { return data_; }
    constexpr T& operator[](std::size_t idx) const { return data_[idx]; }
    constexpr T& at(std::size_t idx) const {
        if (idx >= size_)
            throw std::out_of_range("Span index out of range");
        return data_[idx];
    }

    /* --- Iterators --- */
    constexpr T* begin() const noexcept { return data_; }
    constexpr T* end() const noexcept { return data_ + size_; }

private:
    T *data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace lattice

#endif  // LATTICE_SPAN_HPP

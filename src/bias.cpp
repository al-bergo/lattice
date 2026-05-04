#include "bias.hpp"

namespace lattice {

RecencyWindow::RecencyWindow(std::size_t sz) {
    buf_.resize(sz);
}

void RecencyWindow::push(EntityId new_entity) noexcept {
    buf_[head_] = new_entity;
    head_ = ++head_ % buf_.size();
    if (size_ < buf_.size()) ++size_;
}

void RecencyWindow::clear() noexcept {
    head_ = 0U;
    size_ = 0U;
}

Span<const EntityId> RecencyWindow::view() const noexcept {
    return {buf_.data(), size_};
}

std::size_t RecencyWindow::size() const noexcept {
    return size_;
}

}  // lattice


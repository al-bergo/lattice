#ifndef LATTICE_BIAS_HPP
#define LATTICE_BIAS_HPP

#include "graph.hpp"

#include <vector>

namespace lattice {

/*
 * Fixed-size circular buffer of entities.
 * Size of buffer is set at construction.
 */
class RecencyWindow {
  public:
    explicit RecencyWindow(std::size_t sz); 

    /* --- Modifiers --- */

    void push(EntityId new_entity) noexcept;
    void clear() noexcept;

    /* ---  Element access --- */

    /*
     * Zero-copy view over the entities currently in the buffer. Order is
     * unspecified (physical layout of the ring buffer); callers must treat
     * the result as a set, not a sequence.
     */
    Span<const EntityId> view() const noexcept;

    /* --- Capacity --- */

    std::size_t size() const noexcept;

  private:
    std::vector<EntityId> buf_;
    std::size_t head_ = 0;  // next write position
    std::size_t size_ = 0;  // entries in flight, <= buf_.size()
};
    
}  // lattice

#endif  // LATTICE_BIAS_HPP


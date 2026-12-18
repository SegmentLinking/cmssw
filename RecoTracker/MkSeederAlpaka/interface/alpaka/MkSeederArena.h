#ifndef RecoTracker_MkSeederAlpaka_interface_alpaka_MkSeederArena_h
#define RecoTracker_MkSeederAlpaka_interface_alpaka_MkSeederArena_h

// The seeder's per-event device buffers from one device allocation per stream (the
// arena), reused event after event, instead of one caching-allocator block per buffer. The caching allocator
// rounds each request up to a power of two and keeps the blocks of every size a stream ever needed (a buffer of
// 33 MiB keeps a 64 MiB block); the arena holds the stream's high-water mark of the buffers live at the same time.
//
// - All the seeder's work of an event is on one queue (the module's): a region freed on the host is reused by a
//   later allocation of the same event in queue order, as the caching allocator does for blocks of one queue.
// - Between events (possibly another queue of the stream) the queue of the new event waits for a marker recorded
//   after the previous event's work (beginEvent / endEvent).
// - A request that does not fit (the first events, a larger event) gets a device buffer of its own (not cached),
//   released at the next event; the arena grows to the high-water mark at the next event (its old buffer is freed
//   once its work is done).
// - ScratchCollection<Layout> is a PortableCollection-like owner (view(), const_view()) of a region of the arena of
//   the thread's current producer (ArenaScope); without one it is an ordinary caching-allocator buffer.

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkseeder {

  class Arena {
  public:
    static constexpr std::size_t kAlign = 256;

    // the thread's arena (set by ArenaScope in the producer's acquire / produce)
    static Arena *&current() {
      static thread_local Arena *a = nullptr;
      return a;
    }

    // before the event's first allocation: release the previous event's overflow buffers and grow to the high-water
    // mark seen (both once the previous event's work is done: a host wait, rare), else order the queue after the
    // previous event's work (a device-side wait)
    void beginEvent(Queue &queue) {
      assert(blocks_.empty());
      if (capacity_ == 0 && needed_ == 0)
        needed_ = initialBytes_;
      if (needed_ > capacity_ || !overflow_.empty()) {
        if (marker_)
          alpaka::wait(*marker_);
        overflow_.clear();
        if (needed_ > capacity_) {
          buffer_.reset();
          capacity_ = roundUp(needed_ + needed_ / 32, std::size_t(1) << 20);
          buffer_.emplace(cms::alpakatools::make_device_buffer<std::byte[]>(alpaka::getDev(queue), capacity_));
          ++nGrow_;
        }
      } else if (marker_) {
        alpaka::wait(queue, *marker_);
      }
    }
    // after the event's last use (all regions released on the host, the work enqueued)
    void endEvent(Queue &queue) {
      if (!marker_)
        marker_.emplace(alpaka::getDev(queue));
      alpaka::enqueue(queue, *marker_);
    }
    // a request that does not fit: a buffer of its own (not the caching allocator's: no block of that size kept for
    // the rest of the job), released at the next event once this event's work is done
    std::byte *overflow(Queue const &queue, std::size_t bytes) {
      overflow_.emplace_back(
          cms::alpakatools::make_device_buffer<std::byte[]>(alpaka::getDev(queue), std::max<std::size_t>(bytes, 1)));
      ++nOverflow_;
      return overflow_.back().data();
    }
    // the size of the first event's buffer (the module's arenaInitialMB, default 96 MiB; the high-water mark of PU200
    // ttbar is about 100 MiB); set before the first event
    void setInitialBytes(std::size_t bytes) { initialBytes_ = bytes; }

    // a region of the arena, or nullptr (the caller then uses the caching allocator)
    std::byte *allocate(std::size_t bytes) {
      bytes = roundUp(std::max<std::size_t>(bytes, 1), kAlign);
      std::size_t at = 0;
      auto it = blocks_.begin();
      for (; it != blocks_.end(); ++it) {
        if (it->first >= at + bytes)
          break;
        at = std::max(at, it->first + it->second);
      }
      needed_ = std::max(needed_, at + bytes);
      if (!buffer_ || at + bytes > capacity_)
        return nullptr;
      blocks_.insert(it, {at, bytes});
      return buffer_->data() + at;
    }
    void free(std::byte *p) {
      const std::size_t off = p - buffer_->data();
      auto it = std::find_if(blocks_.begin(), blocks_.end(), [off](auto const &b) { return b.first == off; });
      assert(it != blocks_.end());
      blocks_.erase(it);
    }
    std::size_t capacity() const { return capacity_; }
    std::size_t needed() const { return needed_; }
    unsigned int nGrow() const { return nGrow_; }
    unsigned int nOverflow() const { return nOverflow_; }

  private:
    static std::size_t roundUp(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }
    std::optional<cms::alpakatools::device_buffer<Device, std::byte[]>> buffer_;
    std::optional<Event> marker_;
    std::vector<std::pair<std::size_t, std::size_t>> blocks_;  // (offset, bytes) by offset
    std::vector<cms::alpakatools::device_buffer<Device, std::byte[]>> overflow_;
    std::size_t capacity_ = 0, needed_ = 0, initialBytes_ = std::size_t(96) << 20;
    unsigned int nGrow_ = 0, nOverflow_ = 0;
  };

  // sets the thread's current arena for the scope of a producer call
  class ArenaScope {
  public:
    explicit ArenaScope(Arena *a) : previous_{Arena::current()} { Arena::current() = a; }
    ~ArenaScope() { Arena::current() = previous_; }
    ArenaScope(ArenaScope const &) = delete;
    ArenaScope &operator=(ArenaScope const &) = delete;

  private:
    Arena *previous_;
  };

  // raw storage: a region of the current arena or a caching-allocator buffer
  class ArenaStorage {
  public:
    ArenaStorage(Queue const &queue, std::size_t bytes) {
      if (Arena *a = Arena::current()) {
        if ((data_ = a->allocate(bytes)))
          arena_ = a;
        else
          data_ = a->overflow(queue, bytes);
      }
      if (!data_) {
        fallback_.emplace(cms::alpakatools::make_device_buffer<std::byte[]>(queue, std::max<std::size_t>(bytes, 1)));
        data_ = fallback_->data();
      }
      bytes_ = bytes;
    }
    ~ArenaStorage() {
      if (arena_)
        arena_->free(data_);
    }
    ArenaStorage(ArenaStorage const &) = delete;
    ArenaStorage &operator=(ArenaStorage const &) = delete;
    std::byte *data() const { return data_; }
    std::size_t bytes() const { return bytes_; }

  private:
    std::byte *data_ = nullptr;
    Arena *arena_ = nullptr;
    std::optional<cms::alpakatools::device_buffer<Device, std::byte[]>> fallback_;
    std::size_t bytes_ = 0;
  };

  // a buffer of n T (make_device_buffer<T[]>(queue, n) of the seeder's scratch)
  template <typename T>
  class ScratchBuffer {
  public:
    ScratchBuffer(Queue const &queue, std::size_t n) : storage_{queue, n * sizeof(T)}, n_{n} {}
    T *data() const { return reinterpret_cast<T *>(storage_.data()); }
    std::size_t size() const { return n_; }
    std::size_t bytes() const { return storage_.bytes(); }

  private:
    ArenaStorage storage_;
    std::size_t n_;
  };

  // a PortableCollection-like owner of a layout in the arena (the views and sizes as PortableCollection's)
  template <typename TLayout>
  class ScratchCollection {
  public:
    using Layout = TLayout;
    using View = typename Layout::View;
    using ConstView = typename Layout::ConstView;

    template <std::integral Int>
      requires(!requires { Layout::blocksNumber; })
    ScratchCollection(Queue const &queue, Int size)
        : storage_{queue, Layout::computeDataSize(int32_t(size))},
          layout_{storage_.data(), int32_t(size)},
          view_{layout_} {}

    template <std::integral... Ints>
      requires requires { Layout::blocksNumber; } && (sizeof...(Ints) == std::size_t(Layout::blocksNumber))
    ScratchCollection(Queue const &queue, Ints... sizes)
        : ScratchCollection(queue, std::array<int32_t, sizeof...(Ints)>{int32_t(sizes)...}) {}

    template <std::size_t N>
      requires requires { Layout::blocksNumber; } && (N == std::size_t(Layout::blocksNumber))
    ScratchCollection(Queue const &queue, std::array<int32_t, N> const &sizes)
        : storage_{queue, Layout::computeDataSize(sizes)}, layout_{storage_.data(), sizes}, view_{layout_} {}

    ScratchCollection(ScratchCollection const &) = delete;
    ScratchCollection &operator=(ScratchCollection const &) = delete;

    View &view() { return view_; }
    ConstView const &view() const { return view_; }
    ConstView const &const_view() const { return view_; }
    std::byte *data() const { return storage_.data(); }
    std::size_t bytes() const { return storage_.bytes(); }

  private:
    ArenaStorage storage_;
    Layout layout_;
    View view_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkseeder

#endif

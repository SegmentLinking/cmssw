#ifndef RecoTracker_MkFitAlpaka_interface_EventOfHitsProduct_h
#define RecoTracker_MkFitAlpaka_interface_EventOfHitsProduct_h

// Event product "device EventOfHits" (host side): the input hits, the layers, the binned hits and the bin table, built
// with the number of rows of each in this order.

#include <concepts>
#include <memory>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Common/interface/Uninitialized.h"
#include "DataFormats/Portable/interface/PortableCollection.h"
#include "DataFormats/SoATemplate/interface/SoABlocks.h"
#include "HeterogeneousCore/AlpakaInterface/interface/CopyToHost.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/EventOfHitsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"

namespace mkfitdev {
  GENERATE_SOA_BLOCKS(EventOfHitsBlocksLayout,
                      SOA_BLOCK(hits, HitSoALayout),
                      SOA_BLOCK(layers, LayerSoALayout),
                      SOA_BLOCK(binnedHits, BinnedHitSoALayout),
                      SOA_BLOCK(bins, BinSoALayout))

  GENERATE_SOA_BLOCKS(EventOfHitsMainBlocksLayout,
                      SOA_BLOCK(hits, HitSoALayout),
                      SOA_BLOCK(layers, LayerSoALayout),
                      SOA_BLOCK(bins, BinSoALayout))

  using EventOfHitsBlocks = EventOfHitsBlocksLayout<>;  // the view of the product
  using EventOfHitsMainBlocks = EventOfHitsMainBlocksLayout<>;

  // The memory of the product. The binned hits are an allocation of their own, because the caching allocator rounds up
  // to powers of two and one allocation of everything needs up to twice the memory on the GPU.
  template <typename TDev>
  class EventOfHitsCollection {
  public:
    using MainBlocks = PortableCollection<TDev, EventOfHitsMainBlocks>;
    using BinnedHits = PortableCollection<TDev, BinnedHitSoA>;
    using View = EventOfHitsBlocks::View;
    using ConstView = EventOfHitsBlocks::ConstView;

    EventOfHitsCollection(MainBlocks mainBlocks, BinnedHits binnedHits)
        : mainBlocks_{std::move(mainBlocks)},
          binnedHits_{std::move(binnedHits)},
          view_{mainBlocks_.view().hits(), mainBlocks_.view().layers(), binnedHits_.view(), mainBlocks_.view().bins()} {
    }
    template <typename TQueue>
      requires(alpaka::concepts::Queue<TQueue>)
    EventOfHitsCollection(TQueue const& queue, int nHits, int nLayers, int nBinnedHits, int nBins)
        : EventOfHitsCollection(MainBlocks(queue, nHits, nLayers, nBins), BinnedHits(queue, nBinnedHits)) {}

    View& view() { return view_; }
    ConstView const& const_view() const { return view_; }
    MainBlocks const& mainBlocks() const { return mainBlocks_; }
    BinnedHits const& binnedHits() const { return binnedHits_; }

  private:
    MainBlocks mainBlocks_;
    BinnedHits binnedHits_;
    View view_;
  };

  // The collection, shared with the module that made it, which can keep the memory for a later event. The blocks of the
  // hits can have more rows than the event has hits.
  template <typename TDev>
  class EventOfHits {
  public:
    using Collection = EventOfHitsCollection<TDev>;

    explicit EventOfHits(edm::Uninitialized) noexcept {}
    explicit EventOfHits(std::shared_ptr<Collection> blocks) : blocks_{std::move(blocks)} {}
    template <typename TQueue, std::integral... Ints>
      requires(alpaka::concepts::Queue<TQueue>)
    explicit EventOfHits(TQueue const& queue, Ints... sizes) : blocks_{std::make_shared<Collection>(queue, sizes...)} {}

    auto& view() { return blocks_->view(); }
    auto const& view() const { return blocks_->const_view(); }
    auto const& const_view() const { return blocks_->const_view(); }
    Collection const& collection() const { return *blocks_; }

  private:
    std::shared_ptr<Collection> blocks_;  //!
  };

  using EventOfHitsHostCollection = EventOfHits<alpaka_common::DevHost>;
}  // namespace mkfitdev

namespace cms::alpakatools {
  template <typename TDev>
  struct CopyToHost<mkfitdev::EventOfHits<TDev>> {
    template <typename TQueue>
    static auto copyAsync(TQueue& queue, mkfitdev::EventOfHits<TDev> const& src) {
      using Collection = mkfitdev::EventOfHitsCollection<TDev>;
      auto const& collection = src.collection();
      return mkfitdev::EventOfHitsHostCollection(std::make_shared<mkfitdev::EventOfHitsHostCollection::Collection>(
          CopyToHost<typename Collection::MainBlocks>::copyAsync(queue, collection.mainBlocks()),
          CopyToHost<typename Collection::BinnedHits>::copyAsync(queue, collection.binnedHits())));
    }
  };
}  // namespace cms::alpakatools

#endif

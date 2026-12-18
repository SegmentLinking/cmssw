#ifndef RecoTracker_MkFitAlpaka_test_compareGate_h
#define RecoTracker_MkFitAlpaka_test_compareGate_h

// The agreement gate of the port against MkFitCore, shared by alpaka/testProp.dev.cc and alpaka/testV2p2.dev.cc.

namespace mkfitdev::comparetest {

  // a discrete outcome (propagation status, charge, acceptance) must agree almost always: a near-boundary case may flip
  inline constexpr double kMinAgreement = 0.999;
  // the typical track agrees at the rounding level of a long chain of single-precision operations
  inline constexpr double kMaxMedianDiff = 1e-3;
  // the tail: near-singular updates amplify rounding, but a wrong term moves most tracks well past this
  inline constexpr double kMaxQ99Diff = 1e-2;

}  // namespace mkfitdev::comparetest

#endif

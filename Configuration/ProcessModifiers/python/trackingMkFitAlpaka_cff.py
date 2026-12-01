import FWCore.ParameterSet.Config as cms

# This modifier runs the mkFit chain of the LST step (hits, building and final fit) with Alpaka, in the HLT initial step
# and in the offline highPtTripletStep. trackingMkFitFit does the same with the host modules.
trackingMkFitAlpaka = cms.Modifier()

# In the HLT initial step the input of LST and the mkFit seeds are then also made with Alpaka. The menus with other
# pixel tracks (vector hits, scouting), the one that takes the muon seeds from the seeds of LST and the one with the
# Trajectories for MTD, which need TrajectorySeeds, keep the host seeds.
from Configuration.ProcessModifiers.mtd_at_hlt_cff import mtd_at_hlt
from Configuration.ProcessModifiers.ngtScouting_cff import ngtScouting
from Configuration.ProcessModifiers.phase2CAVectorHits_cff import phase2CAVectorHits
from Configuration.ProcessModifiers.phase2MuonSeedsSelector_cff import phase2MuonSeedsSelector
trackingMkFitAlpakaDeviceSeeds = trackingMkFitAlpaka & ~(
    mtd_at_hlt | ngtScouting | phase2CAVectorHits | phase2MuonSeedsSelector
)

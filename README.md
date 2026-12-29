# LST CMSSW Fork

[![Nightly Testing](https://github.com/SegmentLinking/cmssw/actions/workflows/nightly-testing.yml/badge.svg)](https://github.com/SegmentLinking/cmssw/actions/workflows/nightly-testing.yml)

This fork is used for internal development and validation of the Line Segment Tracking (LST) algorithm. This particular branch is only used to configure our custom CI to check PRs. To look at the code, please view [our master branch](https://github.com/SegmentLinking/cmssw/tree/master), which tracks the [upstream master branch](https://github.com/cms-sw/cmssw) of the official CMSSW repository.

## CI Instructions

The CI is triggered by the presence of the string `run-ci:` in PR comments. The comment must exclusively contain CI instructions and it accepts the following items.

- `run-ci`: (string or list) This is what indicates which workflows you want to run. The available options are:
  - `all`: Run all available workflows (excluding hlt).
  - `standalone`: Run the standalone tests.
  - `cmssw`: Run the CMSSW 34634.712 workflow.
  - `checks`: Run the SCRAM checks.
  - `hlt`: Run the HLT tests.

- `required-prs`: (int or list) PR number or list of PR numbers indicating required PRs that must be merged before checks and tests are run.

- `modifiers`: (string or list) Modifier or list of modifiers that can change some parameters of how the tests run. The available options are:
  - `cpu`: Run the tests on CPU. This is the default behavior when neither `cpu` nor `gpu` is specified. If both `cpu` and `gpu` are specified, tests will run on both.
  - `gpu`: Run the tests on the self-hosted GPU CI. By default (without `cpu`), only the GPU run is performed. If both `cpu` and `gpu` are specified, tests will run on both.
  - `lowpt`: Use the low pT setup.
  - `ci_devel`: Use the development branch of the CI. This is useful for testing things without affecting the main CI setup.

- `release`: (string) Specify the CMSSW release version to use for the tests. If not specified, the latest Integration Build (IB) will be used. If specified, it will be used as reference instead of the master branch.

- `sample`: (string) Sample to use for the standalone, CMSSW, and HLT tests. It has no effect on the SCRAM checks. The available options are:
  - `ttbar`: Use the ttbar sample (175 events for standalone, 100 events for CMSSW and HLT). This is the default.
  - `qcd`: Use the QCD sample (50 events).

- `packages`: (string or list) Package or list of extra packages to be added. By default, `RecoTracker/LSTCore` and `RecoTracker/LST` are added, along with packages that were changed in the PR. However, in cases where the master branch contains changes not reflected in the latest IB, it may be necessary to manually specify additional packages to ensure the tests run correctly.

- `procmodifiers`: (string, list, or dict) Process modifiers to use for the CMSSW and HLT tests. They replace the default ones, so all the wanted procmodifiers must be listed. The default is `trackingIters01,trackingLST` for the CMSSW tests and none for the HLT tests. If a string or list, the procmodifiers will be used for both the PR and target branches. If different procmodifiers are needed for PR and target branches, it should be specified as a dictionary with `pr` and `target` keys, each of which can be a string or a list.

- `data-prs`: (string, list, or dict) External data PRs, as `Subsystem-Package#N` for a PR to `cms-data/Subsystem-Package` or `owner/Subsystem-Package#N` for another repository, used by the CMSSW and HLT tests. The head of each PR is checked out into `$CMSSW_BASE/external/$SCRAM_ARCH/data/Subsystem/Package/data`, where CMSSW finds its files before the release's copy of the data package. At most one PR per data package: its head should come with all the files needed (e.g. based on the cms-data version in the release, or a bundle of several changes). This way a PR does not need to carry new or updated data files. A string or list applies to the PR branch only; to use data PRs for the target branch too (e.g. for a required PR that needs them), give a dictionary with `pr` and `target` keys. Write the `#` without a space before it, otherwise YAML reads the rest as a comment.

### Examples

The most basic example is just running all the workflows with no modifications, which can be done with.

```yaml
run-ci: all
```

The following exemplifies all the available options.

```yaml
run-ci: [standalone, cmssw, checks]
required-prs: [223, 224]
modifiers: [cpu, gpu, lowpt]
release: CMSSW_16_1_0_pre1
sample: qcd
packages: [HeterogeneousCore/AlpakaInterface, DataFormats/Portable]
procmodifiers:
  pr: [trackingIters01, trackingLST, seedingLST]
  target: [trackingIters01, trackingLST]
data-prs: [RecoTracker-MkFit#24, RecoTracker-FinalTrackSelectors#18]
```

Note that lists can also be specified using multiple lines as follows.

```yaml
run-ci:
  - standalone
  - cmssw
  - checks
```

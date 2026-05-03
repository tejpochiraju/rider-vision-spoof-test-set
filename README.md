# Rider Vision spoof attack test set

Public hosting for the `rider-vision` anti-spoofing regression suite asset.

The actual ZIP is published as a GitHub release artefact, pinned by URL +
sha256 in `tests/spoof/dataset.json` of the consuming project.

## Contents

- `rv-spoof-suite-v0.1.zip` — 98 synthesized spoof attack JPEGs (49 print-attack
  simulations + 49 screen-replay simulations) derived from 7 public-domain US
  government face portraits via deterministic OpenCV transforms.
- LICENSE: Public Domain (CC0 1.0). See `LICENSE.txt` inside the ZIP.

## Use

This asset is consumed by the rider-vision spoof-suite test on every CI run.
It is a static pinned dataset; updating it is an explicit PR in the consuming
project that bumps the URL + sha256 and re-captures the baseline.

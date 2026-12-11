---
name: Research RFC / Experiment Proposal
about: Propose a new mechanistic hypothesis, ablation, policy micro-model, or moonshot experiment
title: "[RFC]: "
labels: ["research", "rfc"]
assignees: []
---

## Hypothesis / Problem Statement
What failure mode, scaling bottleneck, or capability does this RFC address?

## Proposed Mechanism
Describe the mathematical or systems mechanism (link relevant sections of `ROADMAP.md`, `docs/RFC_SPLIT_PLANE_ENGINE.md`, or `docs/KVLINK_ENGINEERING_JOURNEY.md`).

## Paired Control & Ablation Design
- **Control Baseline:** (e.g., Native contiguous prefill or current KVDeck v0.4.3)
- **Dataset / Suite:** (OOD split? Zero train/eval leakage verified?)
- **Mandatory Telemetry:** Accuracy/Pass@1, `MeanGen`, `MedianGen`, `MaxGen`, `Cutoffs` (`max_tokens >= 65536` for thinking models), TTFT/Compose latency, and Ugly-Twin negative control.

## Open Questions
What needs feedback or community benchmarks before merging?

# Next validation · 50 distinct coding problems

**Proposed only.** The five-problem check found a tie-breaking bug and a limitation of our own judge. It cannot establish which model setup is generally stronger. A gap of one problem changes the score by 20 percentage points here. With 50 problems the same one-problem gap is two points.

## What counts as success?

Behavior is primary. A correct solution inside a single unambiguous Markdown code box passes once the evaluator extracts it. Preserve its original reply. Report whether the reply was plain code and whether it worked without cleanup as separate integration checks. Never repair logic or silently regenerate a failed answer. If a valid solution is blocked by a judge rule, show that count separately and review the same rule on every arm.

## Proposed workload

Select 50 new tasks, ten each in text and Unicode handling, numeric correctness, graph and scheduling logic, state and recovery, and repository-style edits with neighboring behavior to preserve. Keep the five original problems as practice cases outside the new denominator. Include duplicates, boundary values, ties, empty inputs and intentionally misleading near-matches within each family. Do not count variations of one problem as independent problems.

Before any answer is sampled, freeze the specifications, hidden tests, answers from an independent implementation, known incorrect examples, handling of code boxes, resource limits and scoring procedure. Test the evaluator on held-out solutions using normal Python idioms, including list sort keys. Discard a broken test only under an explicit rule that applies to every setup.

## Comparisons and decisions

1. **Judge rehearsal.** Run trusted correct and deliberately wrong solutions offline. Require the correct ones to pass and the wrong ones to fail for the expected reason. Exercise the isolation boundary and verify input arguments stay unchanged.
2. **Ten-problem pilot.** Use two problems per family. Compare stock text, custom text and mounted KV on the same inputs. Count the pilot toward the 50 only if protocol, tests, scoring and sampling stay frozen. If they change, reserve a fresh pilot.
3. **Remaining 40.** Balance order, preserve every attempt, and report per-family outcomes. Count full problem wins, losses, ties and unknowns. Give paired uncertainty intervals. A small gap or no statistically resolved difference cannot establish equivalence. Predeclare the acceptable regression margin and required precision before any release claim.
4. **Attribution.** Treat the stock comparison as a comparison of whole setups. To identify causes, hold the runtime, weights and adapter constant when switching between text and KV. Separately vary the adapter on the same runtime. A trained model, a different template and a new cache implementation are three different interventions.
5. **Replication.** Use additional seeds on a preselected subset if warranted. Report stability separately from how many distinct tasks were solved.

## Cost estimate

The 15 measured calls took 613.3251 seconds in total, including request-side setup for mounted blocks. Individual calls ranged from 2.38 to 133.94 seconds. If future tasks have a similar mix, 10 problems across three setups would take about 20 minutes of sequential call time, and all 50 about 102 minutes. These projections omit server switches, waiting for capacity, thermal pauses, test execution and reruns. They are not timing guarantees.

The receiving project’s owner decides whether to start the longer run. No model job follows from this proposal.

## Study 10 follow-up · Smaller edits and shared parses

The first 121 closed pairs were replayed locally from frozen candidate edits. Both arms matched the rendered source digest for each issue. A second edit reader reconstructed the strictly parseable outputs against the base files. The recorded classification rule ran before rescoring, and all frozen strict scores reproduced. No generated code ran.

| Text edit size relative to mounted | Both match | Text alone | Mounted alone | Neither |
|---|---:|---:|---:|---:|
| Smaller | 1 | 0 | 0 | 24 |
| Equal | 7 | 3 | 1 | 15 |
| Larger | 3 | 0 | 0 | 15 |
| Only text parsed | 0 | 0 | 0 | 2 |
| Only mounted parsed | 0 | 0 | 7 | 35 |
| Neither parsed | 0 | 0 | 0 | 8 |

Preferring a smaller text edit switched 25 choices. Zero gains and zero losses left reference-tree agreement at 19/121. The preregistered improvement criterion failed. The four shared-parse disagreements all occurred on equal-sized edits.

### Does text lead after matching the 48k-character cohort?

For the 58 distinct issues in the 48k-character window, text scored 7/36 among its own parses and mounted scored 8/56. Exactly 36 issues parsed in both arms. Among those 36, five matched both reference trees, two matched only text and 29 matched neither. That gives text a 2/36 lead on shared parses. Equal issue weighting gives the same difference because each issue occurs once. Among the remaining 22, twenty parsed only on mounted input and three of those matched the reference. Two failed to parse in both arms.

### Teaching exercise

Which method wins if an unparsable edit counts as a miss? Add the three sole mounted matches to the five shared ones. Mounted leads 8/58 to 7/58 across the full cohort. Conditioning on a successful parse answers a different question from whether the method produced a reference-equivalent result at all. Neither establishes functional correctness.

### Next decision

Do not use edit size alone to select a repair. Blind regression checks on the four equal-size disagreements would discriminate candidates. Until then, report their behavioral outcomes as unknown.

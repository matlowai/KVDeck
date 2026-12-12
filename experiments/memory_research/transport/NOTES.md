# Offline transport

The synthetic chat pair consumed six logical positions and generated eight
tokens. C reported zero hits and three fresh positions. D reported two hits
and one fresh position. Each first reasoning delta arrived three ticks after
start and the terminal marker arrived at eight. A role delta did not start
the token clock. Both streams stopped normally.

A falsifier would be an accepted pair after reversing the revisions or
changing the template on one side. Both changes failed. Moving one fresh
position to cached in the counter snapshot also failed despite unchanged
logical input. Missing cache detail leaves both physical counts unknown.
Missing final usage, missing stop information and incomplete streams fail
recording. A length cutoff remains visible and fails comparison.

Run `python3 -B -m unittest discover -v` here with the parent lab and
checkout on PYTHONPATH. Seven tests passed locally, including the optional
Studio test. It skips when adapter source is unavailable.

## Integration boundary

Feed record one timestamped byte line at a time from a single request in
a common integer clock. The supported subset has single-line JSON events,
one choice, final usage and a terminal marker. TTFT measures client arrival
of reasoning, content or a tool delta. It stays unknown without such a
delta. Elapsed time ends at the marker. Neither measures server execution.

Use the returned pseudonymous keys in journal intervals. Keep hashes local
because predictable inputs can be guessed. The evidence digest covers the
ordered revisions, messages, template, positions, tokens, tools and sampling.
Callers must bind these to actual rendered inputs and mount generations.
The parser trusts stream routing and supplied clocks. Matching stops and
balanced counters establish neither answer quality nor tool equivalence.
The pair helper covers serialized chat or following reader calls only.
A complete run still needs independent preparation, publication, tool and
release intervals joined through the phase journal.

Both local Studio stream methods parsed the synthetic response with payload
construction and request I/O mocked. Both returned final prompt and generation
counts and the stop reason. Source inspection found only the mounted path
explicitly requests streamed usage. Neither completion event carries the
cache split. Both can substitute estimates or defaults for missing fields.
Capture before that conversion. Payload rendering, real mounts, overlapping
requests and the agent loop remain untested.

## Controller sequence diagnostic

The controller measured one greedy seed with a 65,536 output allowance.
D ran before C on the original revision with two calls each. The changed
revision had one call each in reverse order. All six answers were exact.
MeanGen was 65.83, MaxGen 119 and Cutoffs 0. Counters balanced and owned
handles were released. No answer or lifecycle failure was reported.

Including extraction, D used 974 fresh positions against 966 for C.
D spent 898 on the two source builds and 76 on calls. The anchor reused
all 65 positions. The unchanged repeat still required six fresh positions
for D and zero for C. The cache was never reset. Templates and positions
differed, so this diagnostic fails matched input eligibility. Direct calls
outside the agent loop cannot establish transport parity, a speed advantage
or release readiness. No inference was run for this node.

Next bind both outbound renderings to ordered revision and position evidence,
request final usage on both paths and join independent counter boundaries.
Require unchanged reuse and stale revision refusal before attributing costs
to a verified following reader.

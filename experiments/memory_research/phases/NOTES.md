# Phase journal

The synthetic publication admits one extraction and completes zero chats.
Four padded body positions, two primer positions and one sentinel cost seven
logical positions. Five are fresh and two cached. Generation adds one output.
The following reader adds five logical positions and zero fresh positions.
These observations describe accounting only.

A falsifier is a successful journal after moving one cached position to fresh
on the reader while keeping both engine snapshots fixed. Logical input still
balances. The split control rejects that change.

Run from this node with `python3 -B -m unittest discover -v`.

## Contract and gaps

Pass capture rows and ordered intervals to `journal` for one serialized stream.
Both use half-open start and end times in common integer ticks. Each interval
supplies a phase, ordered request_ids and cumulative before and after metric
maps. Intervals must touch. Repeated phases are allowed. The caller determines
the span and must check coverage before claiming a complete run.

Chat is the default request kind. Mark extractions with kind extract and supply
body, primer and sentinel counts alongside capture usage. Use an explicit zero
primer for the initial primer build. Prepare and publication admit extractions,
tools and release are server-idle, and follow-up can include both kinds.
A failed join invalidates the supplied span. Receipts omit request keys.

The historical combined turn lacks separate boundaries, wire identities and
per-request cache splits. Aggregate balance cannot recover them. Snapshots
also cannot expose a reset that catches up between observations. The journal
trusts the supplied clock, request labels and extraction breakdown.

Next compare independently recorded publication boundaries and reader usage
against a complete capture when available. Require every request to reconcile
once before reporting a phase split.

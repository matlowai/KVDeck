/**
 * Restore chat from the same thread that the timeline reads. Preserve in-flight
 * rows and local swipes. Never infer a stored turn from a message's DOM position.
 */
export function reconcileHistory(state) {
  if (state.chatStreaming || state.privateDraft) return false;
  const st = state.studioState;
  const thread = st?.threads?.find(t => t.id === st.activeThreadId);
  const id = thread?.id || null;
  const same = state.chatThreadId === id;
  const turns = Array.isArray(thread?.turns) ? thread.turns : [];
  const signature = JSON.stringify(turns.map(t => [t.id, t.paged_out, t.user, t.assistant]));
  if (same && state.chatSignature === signature) return false;

  const previous = same ? state.chatTurns : [];
  const byId = new Map();
  const local = new Map();
  let after = null;
  for (const row of previous) {
    const hasStoredSwipe =
      row.role === "assistant" && Array.isArray(row.swipes) && row.swipes.some(v => v.serverTurnId && !v.localOnly);
    if (row.localOnly && !hasStoredSwipe) {
      if (!local.has(after)) local.set(after, []);
      local.get(after).push(row);
    } else if (row.role === "assistant" && (row.serverTurnId || hasStoredSwipe)) {
      const anchor = row.serverTurnId || row.swipes.find(v => v.serverTurnId && !v.localOnly)?.serverTurnId;
      after = anchor;
      for (const v of row.swipes || []) {
        if (v.serverTurnId) byId.set(v.serverTurnId, row);
      }
      if (anchor) byId.set(anchor, row);
    }
  }

  const rows = [...(local.get(null) || [])];
  const ids = new Set(turns.map(t => t.id));
  for (const [i,t] of turns.entries()) {
    if (!t.id) continue;
    const ref = { serverTurnId: t.id, threadId: id, turnIndex: i };
    const prior = byId.get(t.id);
    // A regenerated response is already represented by the visible swipe set.
    // If the branch has been truncated, rebuild the remaining rows from disk.
    const firstStoredId = prior?.swipes?.find(v => ids.has(v.serverTurnId))?.serverTurnId;
    const group =
      prior?.swipes?.length > 1 &&
      Boolean(firstStoredId) &&
      prior.swipes.every(v => v.localOnly || ids.has(v.serverTurnId));
    if (group && firstStoredId !== t.id) continue;
    const user = { ...ref, id: 'u_' + t.id, role: "user", content: String(t.user ?? "") };
    rows.push(user);
    if (group) {
      prior.threadId = id;
      rows.push(prior);
      rows.push(...(local.get(prior.serverTurnId || firstStoredId) || []));
    } else {
      const content = String(t.assistant ?? "");
      const unchanged = prior?.content === content && prior.swipes?.length === 1;
      rows.push({
        ...(unchanged ? prior : {}), ...ref, id: unchanged ? prior.id : 'a_' + t.id,
        role: "assistant", content, receipt: t.receipt || null, pagedOut: Boolean(t.paged_out),
      });
      rows.push(...(local.get(t.id) || []));
    }
  }
  state.chatTurns = rows;
  state.chatSignature = signature;
  state.chatThreadId = id;
  return true;
}

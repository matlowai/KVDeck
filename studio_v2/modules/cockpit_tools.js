/** Built-in, cross-door tools. The manifest owns operation names and schemas. */
import { api, requestJson } from "./api_client.js";
import { stripThinkBlocksForSpeech } from "./a11y_voice.js";

export const clientId = globalThis.crypto?.randomUUID?.() || "";
export const speakable = value => stripThinkBlocksForSpeech(String(value ?? "")
  .replace(/<think\b[^>]*>[\s\S]*?(?:<\/think>|$)/gi, "")
  .replace(/<[^>]*>/g, " ").replace(/(?:file:\/\/)?\/(?:mnt|home|etc|var|tmp)\/\S*/g, "[local]")
  .replace(/data:[^\s]+/g, "[media]")).split(/\s+/).slice(0, 100).join(" ");

export function freshness(utc, now = Date.now()) {
  const age = (now - Date.parse(utc)) / 1000;
  if (!Number.isFinite(age) || age < -5) return { stale: true, label: "Time unavailable" };
  const label = age >= 3600 ? Math.floor(age / 3600) + "h" :
    age >= 60 ? Math.floor(age / 60) + "m" : Math.max(0, Math.floor(age)) + "s";
  return { stale: age > 90, label: (age > 90 ? "Stale · " : "") + label + " ago" };
}

export function failure(error_code, message, candidates = []) {
  return { ok: false, error_code, error: message, spoken_summary: speakable(message),
    recovery_hint: "Refresh the relevant list and choose an exact item.", candidates: candidates.slice(0, 3) };
}

export function validate(schema, value) {
  if (schema.type === "object") {
    if (!value || typeof value !== "object" || Array.isArray(value)) return false;
    if (!(schema.required || []).every(k => Object.hasOwn(value, k))) return false;
    if (!Object.entries(value).every(([k,v]) => Object.hasOwn(schema.properties, k) && validate(schema.properties[k], v))) return false;
    if (schema.oneOf && schema.oneOf.filter(branch =>
      Object.entries(branch.properties || {}).every(([k,s]) => value[k] === s.const) &&
      (branch.required || []).every(k => Object.hasOwn(value, k))).length !== 1) return false;
    return true;
  }
  if (schema.enum && !schema.enum.includes(value)) return false;
  if (schema.type === "array") return Array.isArray(value) && value.length <= schema.maxItems && value.every(v => validate(schema.items, v));
  if (schema.type === "boolean") return typeof value === "boolean";
  if (schema.type === "string") return typeof value === "string" &&
    Array.from(value).length >= (schema.minLength || 0) && Array.from(value).length <= schema.maxLength;
  return Number.isFinite(value) && (schema.type !== "integer" || Number.isInteger(value)) &&
    value >= schema.minimum && value <= schema.maximum;
}

export function mediaItems(snapshot) {
  const seen = new Set();
  const files = [];
  for (const card of [...(snapshot.waiting_human || []), ...(snapshot.ready_frontier || []), ...(snapshot.recent_done || [])]) {
    for (const a of card.artifacts || []) {
      if (!a.artifact_id || seen.has(a.artifact_id)) continue;
      seen.add(a.artifact_id);
      files.push({ ...a, parent: card.decision_id || card.id, slot_ref: "#" + (files.length+1) });
    }
  }
  return files;
}

export function resolveRef(snap, collection, ref, args) {
  const rows = collection === "media" ? mediaItems(snap) :
    collection === "queue" ? snap.ready_frontier : snap.waiting_human;
  const handle = snap.collections?.[collection];
  const key = collection === "media" ? "artifact_id" : "id";
  const candidates = (rows || []).slice(0,3).map(r => ({
    id: r[key], title: speakable(r.title || r.display_name), slot_ref: r.slot_ref }));
  if (!ref || !handle) throw failure("MISSING_REF","Choose a recorded item.", candidates);
  if ((ref.startsWith("#") || args.list_id || args.list_revision) &&
      (args.list_id !== handle.list_id || args.list_revision !== handle.list_revision ||
       args.provider_id !== handle.provider_id)) {
    throw failure("REVISION_CHANGED","The list changed or the reference is unbound.",candidates);
  }
  const matches = rows.filter(r => (!args.comparison_id || r.comparison_id === args.comparison_id) &&
    (ref.startsWith("#") ? r.slot_ref === ref : r[key] === ref || r.display_name === ref || r.comparison_role === ref));
  if (matches.length !== 1) throw failure(matches.length ? "AMBIGUOUS_REF" : "ITEM_NOT_FOUND",
    "Choose a unique item from this list.", candidates);
  return matches[0];
}

export function briefing(s) {
  const pending = (s.waiting_human || []).filter(w => !w.resolved && !w.deferred);
  const age = freshness(s.observed_utc);
  const fleet = s.fleet_health || {};
  const running = (s.queue_lanes || []).flatMap(l => l.tasks || []).filter(t => t.status === "running");
  const top = running.find(t => t.tier === "P0_CRITICAL") || running[0];
  const ram = fleet.host_ram?.available_gib;
  const message = [
    age.stale && "Snapshot " + age.label + ".",
    pending.length + " awaiting review.",
    ...pending.slice(0, 3).map(w => w.slot_ref + " " + speakable(w.title).split(" ").slice(0,8).join(" ") + "."),
    top && "Running " + speakable(top.title).split(" ").slice(0,8).join(" ") + ".",
    Number.isFinite(ram) ? ram + " GiB available." : "Memory unreported.",
    freshness(fleet.observed_utc).stale && "Fleet readings are dated or unavailable.",
    s.omissions?.length && "Some sources are missing.",
    s.bridge_feed?.length && "Latest message " + s.bridge_feed.at(-1).msg_id + ".",
  ].filter(Boolean).join(" ");
  return speakable(message);
}

export function createCockpitTools({ cockpit, normalize }) {
  let manifest;
  let loading;
  const dispatched = new Set();
  async function load() {
    if (!loading) loading = requestJson("/api/mission_control/cockpit/manifest").then(m => {
      if (!m.ok || m.namespace !== "cockpit" || m.manifest_version !== "1.0.0" ||
          m.tools?.length !== 11 || !m.capabilities?.bound_approvals ||
          !m.tools.every(t => /^cockpit\.[a-z][a-z0-9_]*$/.test(t.name)) ||
          new Set(m.tools.map(t=>t.name)).size !== 11) throw Error("Unsupported cockpit manifest");
      manifest = m;
      cockpit?.setManifest(m);
      return m;
    }).catch(e => { loading = null; throw e; });
    return loading;
  }

  async function execute(name, args = {}, native = false) {
    try {
      const spec = (await load()).tools.find(t => t.name === name);
      if (!spec || !validate(spec.inputSchema, args)) return failure("INVALID_COCKPIT_ARGS","Check the tool name and argument types.");
      const s = await cockpit.snapshot(args.provider_id);
      const kind = name.slice(8);
      const summary = s.summary || {};
      const wrap = (data, speech) => ({ ok:true, data, revision:s.revision, observed_utc:s.observed_utc,
        stale:freshness(s.observed_utc).stale, spoken_summary:speakable(speech) });
      if (kind === "briefing") return wrap({ collections:s.collections, omissions:s.omissions,
        ...(args.depth === "full" ? {fleet:s.fleet_health, local_llms:s.local_llms} : {}) }, briefing(s));
      if (kind === "list_inbox") {
        const all = s.waiting_human.filter(w => (!w.resolved || args.include_resolved) && (!w.deferred || args.include_deferred));
        const start = Number(args.cursor || 0);
        if (!Number.isSafeInteger(start) || start < 0) throw failure("INVALID_CURSOR","Choose a valid cursor.");
        const rows = all.slice(start,start+(args.limit || (args.detail === "full" ? 25 : 4)));
        return wrap({ ...s.collections.waiting_human, total:all.length,
          next_cursor:start+rows.length<all.length ? String(start+rows.length) : null,
          items:rows.map(w => args.detail === "full" ? w : {slot_ref:w.slot_ref,id:w.decision_id,
            title:speakable(w.title).slice(0,96),version:w.decision_version,artifacts:w.artifacts?.length}) },briefing(s));
      }
      if (kind === "list_queue") {
        const lanes = s.lanes || [];
        const lane = args.lane === "person" && !lanes.includes("person") ? lanes.find(l=>l.startsWith("human_")) || args.lane : args.lane;
        if (lane && lanes.length && !lanes.includes(lane)) throw failure("UNKNOWN_LANE",`There is no lane "${lane}" here. The lanes are: ${lanes.join(", ")}.`);
        const rows = s.ready_frontier.filter(t=>(!lane||lane===t.lane)&&(!args.tier||t.tier===args.tier));
        return wrap({ ...s.collections.queue, total:rows.length, items:args.detail==="full"?rows:rows.slice(0,4).map(t=>({
          slot_ref:t.slot_ref,id:t.id,title:speakable(t.title).slice(0,88),lane:t.lane,status:t.status,tier:t.tier,
          blocked_by:t.skip_reasons?.map(x=>x.code)})), ...(args.include_done?{recent_done:s.recent_done}:{}),
          paused:s.queue_lanes.filter(l=>l.paused).map(l=>l.lane) },
          summary.queued_count+" queued, "+summary.running_count+" running. "+(rows[0]?.title || "No matching items."));
      }
      if (kind === "agent_bridge" && args.action === "status") {
        const items = s.bridge_feed.filter(m=>!args.target||m.msg_id.startsWith(args.target)).slice(-(args.limit||3));
        return wrap({items}, items.at(-1)?.summary || "No matching bridge messages.");
      }
      if (kind === "trace_retro") {
        const data = await cockpit.retro(args.task_id||args.task_ref,args.last||3,args.cursor);
        return wrap(data,data.spoken_summary);
      }
      if (kind === "focus_view") {
        const group = Object.values(s.collections).find(h=>h.list_id===args.list_id)?.collection;
        let ref = args.focus_ref;
        if (ref?.startsWith("#")) {
          if (!group) throw failure("AMBIGUOUS_REF","Name the list first.");
          const row = resolveRef(s,group,ref,args);
          ref=row.artifact_id||row.id;
        }
        await cockpit.focus(args.mode || "console",ref,args.door);
        return wrap({mode:cockpit.mode(),ref},"Cockpit view opened.");
      }
      if (kind === "inspect_media") {
        const media = resolveRef(s,"media",args.artifact_ref,args);
        const result = await cockpit.inspect(media,args.play===true);
        const out = wrap({artifact_id:media.artifact_id,sha256:media.sha256,metrics:media.metrics,...result},result.status);
        if(args.include_contact_sheet) {
          const sheet = mediaItems(s).find(a=>a.parent===media.parent && a.media_type==="image/png");
          if (native && sheet) out.dataUrls = [await cockpit.contactSheet(sheet)];
          else out.data.omission = "No authorized PNG preview on this channel.";
        }
        return out;
      }
      // Nothing from a tool (including dry_run:false) can approve itself.
      return await cockpit.propose(name,args);
    } catch (e) {
      return e.payload || (e.error_code ? e : failure("COCKPIT_UNAVAILABLE",speakable(e.message)));
    }
  }
  function descriptors() {
    return (manifest?.tools || []).map(tool=>({
      ...tool, skinId:"studio_core",
      annotations:{readOnlyHint:tool.risk==="read_ui",consequentialHint:tool.risk==="mutate",untrustedContentHint:true},
      execute:async args=>normalize(await execute(tool.name,args,true)),
    }));
  }
  async function dispatch(ev) {
    if (ev.replayed || !ev.call_id || (ev.owner_id && ev.owner_id!==clientId) || dispatched.has(ev.call_id)) return;
    dispatched.add(ev.call_id);
    if(dispatched.size>256) dispatched.delete(dispatched.values().next().value);
    const result = await execute(ev.name,ev.arguments);
    await api.sendWebMCPResult({call_id:ev.call_id,owner_id:clientId,ok:result.ok===true,result,error:result.error});
  }
  return {load,descriptors,dispatch,execute};
}

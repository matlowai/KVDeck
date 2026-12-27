/** DOM fragments only. The controller owns drafts, focus, operations and clocks. */
import { dispatchContext, clipGuard, named, qualityView } from "./cockpit_context.js";
import { escapeHtml as esc } from "./utils.js";
import { freshness, speakable, mediaItems } from "./cockpit_tools.js";

export const text = x => esc(speakable(x));
const n = (v, unit = "") => Number.isFinite(v) ? v.toLocaleString("en-US", { maximumFractionDigits: 2 }) + unit : "—";
const short = s => s ? esc(String(s).slice(0,12)) : "Unavailable";
const laneName = s => text(s).replace(/^(.)(.*):(\d+)$/, (_, a, rest, n) => `${a.toUpperCase()}${rest} · GPU ${n}`);
/** The graphics cards that the provider reports or has work for, as MACHINE:NUMBER. */
export const gpuLanes = s => [...new Set([...(s.queue_lanes||[]).map(l=>l.lane),...(s.fleet_health?.gpus||[]).map(g=>g.id)])].filter(x=>/:\d+$/.test(x||"")).sort();
/** The lanes that a render can go to: all that the queue has, except those for the processor and for a person. */
export const renderLanes = s => (s.lanes||gpuLanes(s)).filter(x=>x!=="cpu"&&x!=="person"&&!x.startsWith("human_"));
const option = (v, label, current) => `<option value="${esc(v)}" ${current===v?"selected":""}>${text(label)}</option>`;
export const tag = (label, tone="") => `<span class="cp-tag ${tone}">${text(label)}</span>`;
export const btn = (action,label,id="",extra="") =>
  `<button type="button" class="cp-button" data-cp="${action}" data-id="${esc(id)}" ${extra}>${esc(label)}</button>`;
const pending = s => s.waiting_human.filter(x=>!x.resolved);

export function timeLabel(utc, forceStale=false) {
  const age=freshness(utc);
  return `<time data-cp-time="${esc(utc)}" title="${esc(utc || "No observation time")}" class="${age.stale||forceStale?"cp-warning":""}">${age.label}</time>`;
}

const sourcePicker = s => {
  const providers = s.plugins?.registered || [];
  return providers.length>1 ? `<select aria-label="Read from" id="mc-provider-select">${providers.map(p=>option(p.id,p.name||p.id,s.provider.id)).join("")}</select>` : "";
};

/** Nobody writes anything for this page, as in most projects. */
export const nothingConnected = s =>
  s.provider?.status==="empty" && !(s.waiting_human||[]).some(x=>!x.resolved) && !(s.queue_lanes||[]).some(l=>l.running_ids?.length);

export const emptyPage = s => `<div class="cp-panel"><h2>Nothing is connected here</h2>
  <p>This page is for people who have several agents at work with a list of their own. It shows what they do, what waits for you and what they found, once they write it into a file of this project. docs/MISSION_CONTROL_PLUGIN_SEAM.md says how. For everything else in KVDeck you do not need it.</p>
  <div class="cp-row">${sourcePicker(s)}${btn("refresh","Look again","","id=\"btn-mc-refresh\"")}</div></div>`;

export function toolbar(s,ui) {
  const labels = {compact:"Compact",console:"Console",media:"Media Theater"};
  return `${ui.mode!=="media"?'<a class="cp-skip" href="#cp-inbox">Skip to Waiting for you</a>':""}
    <div class="cp-toolbar">
      <div role="group" aria-label="Cockpit view" class="cp-tabs">${Object.entries(labels).map(([id,name]) =>
      btn("mode",name,id,`aria-pressed="${id===ui.mode}"`)).join("")}</div>
      <div class="cp-row">
      ${ui.overlay?btn("mic",ui.micMuted?"Unmute mic":"Mute mic"):""}
      ${sourcePicker(s)}
      ${btn("brief","Brief me")} ${btn("mute",ui.muted?"Sound off":"Sound on","","aria-label=\"Toggle earcons\"")}
      ${btn("refresh","Refresh","","id=\"btn-mc-refresh\"")}
      ${ui.overlay?btn("close","Close"):""}</div>
    </div>
    <div class="cp-source" id="mc-provider-badge">
      <span>${text(s.provider.name||s.provider.id)} · ${text(s.provider.status==="live"?"connected":s.provider.status || "Unknown")} · ${timeLabel(s.observed_utc || s.generated_utc)}</span>
      <span>${ui.mode!=="console"&&s.focus?.mode?text(s.focus.mode.replaceAll("_"," "))+" · ":""}${s.revision?"Revision "+short(s.revision):"Legacy snapshot · read only"}</span>
    </div>
    ${s.omissions?.length?`<details class="cp-missing"><summary>${s.omissions.length} missing sources</summary>
    ${s.omissions.map(o=>text([o.source,o.reason].filter(Boolean).join(" · ") || o)).join("<br>")}</details>`:""}`;
}

export function fleet(s,compact=false) {
  const f=s.fleet_health||{}, ram=f.host_ram||{}, dogs=f.watchdogs||{};
  const gpu = f.gpus || [];
  const ids=[...new Set([...gpuLanes(s),...gpu.map(g=>g.id)])];
  const rows=ids.map(id=>{
    const g=gpu.find(g=>g.id===id);
    const tasks=s.queue_lanes?.find(l=>l.lane===id)?.running_ids||[];
    const when=g?.observed_utc || f.observed_utc;
    const state=!g?"Unreported":freshness(when).stale||f.stale?"Stale":g.axes?.execution||"Unknown";
    const old=state==="Stale"?" is-old":"";
    if(compact) return tag(id+" · "+(state==="Stale"?state:n(g?.util_pct,"%")),state==="Stale"?"warn":"");
    return `<article class="cp-gpu cp-aging${old}" data-cp-seen="${esc(when)}">
      <div class="cp-between"><strong>${laneName(id)}</strong>${tag(state,state==="Stale"?"warn":state==="active"?"good":"")}</div>
      <p class="cp-old">No current reading. The numbers of the last one are no longer shown.</p>
      <div class="cp-now"><div class="cp-metrics"><b>${n(g?.util_pct,"%")}</b><span>${n(g?.power_w," W")} · ${n(g?.temp_c," °C")}</span></div>
      <div class="cp-meter"><span>VRAM</span><span>${n(g?.vram_used_mib)} / ${n(g?.vram_total_mib)} MiB</span></div>
      ${Number.isFinite(g?.vram_used_mib)&&g?.vram_total_mib>0?`<progress aria-label="${laneName(id)} VRAM used" value="${g.vram_used_mib}" max="${g.vram_total_mib}"></progress>`:""}</div>
      <details><summary>${tasks.length?tasks.length+" assigned":"Device details"} · ${timeLabel(when)}</summary>
        <p>${text(g?.name||"Waiting for GPU observation")}</p>
        ${["execution","verification","integration","connectivity"].map(k=>`<div class="cp-between">${k} <strong>${text(g?.axes?.[k]||"unknown")}</strong></div>`).join("")}
        ${tasks.map(id=>btn("trace",id,id)).join("")}
      </details>
    </article>`;
  }).join("") || "<p>No graphics card reported.</p>";
  return `<section aria-label="Fleet health" class="cp-fleet">
     <div class="${compact?"cp-row":"cp-gpus"}">${rows}</div>
     <div class="cp-health"><span class="cp-aging${freshness(f.observed_utc).stale?" is-old":""}" data-cp-seen="${esc(f.observed_utc)}">Host RAM <span class="cp-now"><b>${n(ram.available_gib," GiB")}</b> available</span><span class="cp-old">no current reading</span> · floor ${n(ram.floor_gib," GiB")}</span>
     ${Object.entries(dogs).map(([k,d])=>{
       const label=named(k);const known=d?.observed_utc && !freshness(d.observed_utc).stale;
       return tag(label+" · "+(known?d.status||"unknown":d?.observed_utc?"stale":"unreported"),known&&d?.status==="alert"?"warn":"");
     }).join("")}${compact?"":btn("models","Local models ↓")+btn("quality","KV quality ↓")}</div></section>
    ${compact?"":dispatchContext(s)}`;
}

export function inbox(s,ui) {
  const cards=pending(s), work=cards.filter(x=>!x.deferred), held=cards.filter(x=>x.deferred);
  function card(item) {
    const id=esc(item.decision_id), active=ui.selected===item.decision_id;
    const files=(item.artifacts||[]).filter(a=>/^(audio|video|image)\//.test(a.media_type));
    return `<article class="cp-case" data-case="${id}" data-mc-item="${id}">
      <h3><button type="button" class="cp-case-head" data-cp="case" data-id="${id}" aria-expanded="${active}">
        <span class="cp-index">${esc(item.slot_ref||"·")}</span><span>${text(item.title)}</span><span aria-hidden="true">${active?"−":"+"}</span>
      </button></h3>
      ${active?`<div class="cp-case-body">
        <div class="cp-row">${tag(item.tier || "Unranked","info")} ${tag(item.action_scope||"Human review")} ${item.deferred?tag("Deferred","warn"):""}</div>
        <p>${text(item.prompt || item.context_summary || "No additional instructions.")}</p>
        ${files.length?`<div class="cp-files">${files.map((a,i)=>btn("inspect",(a.role||"Media")+" "+(i+1)+" · "+a.display_name,a.artifact_id)).join("")}</div>`:""}
        <details><summary>Evidence · ${short(item.evidence_sha256)}</summary>
          <p class="mono">${id}<br>${esc(item.evidence_sha256 || "No evidence digest")}<br>${text(item.cutoff_t0 || "No cutoff recorded")}</p>
          ${(item.artifacts||[]).map(a=>`<p>${text(a.display_name)} · ${text(a.status)} · ${short(a.sha256)}</p>`).join("")}
        </details>
        ${s.provider.capabilities?.resolve_inbox&&ui.enabled?`
          <label class="cp-label">Decision rationale<input name="reason" data-draft="reason-${id}" maxlength="512" placeholder="Add a note for this decision"></label>
          <div role="group" aria-label="Decision for ${text(item.title)}" class="cp-row">
          ${(item.allowed_choices||[]).filter(v=>["accept","reject","defer"].includes(v)).map(v=>
            btn("decision",v==="accept"?"Approve":v==="reject"?"Reject":"Defer",item.decision_id,`data-choice="${v}"`)).join("")}</div>`
          :'<p>Read-only provider · waiting for decision support</p>'}
        </div>`:""}
      </article>`;
  }
  return `<section class="cp-panel" aria-labelledby="cp-inbox">
    <div class="cp-between"><h2 id="cp-inbox" tabindex="-1">Waiting for you</h2>${tag(work.length+" pending","warn")}</div>
    ${work.map(card).join("")||'<p>No pending decisions in this snapshot.</p>'}
    ${held.length?`<details ${held.some(i=>i.decision_id===ui.selected)?"open":""}><summary>Deferred · ${held.length}</summary>${held.map(card).join("")}</details>`:""}
    ${s.waiting_human.some(i=>i.resolved)?`<details><summary>Previous decisions</summary>${s.waiting_human.filter(i=>i.resolved).map(i=>`<p>${text(i.title)} · ${text(i.resolution?.choice||"Resolved")}</p>`).join("")}</details>`:""}
  </section>`;
}

export function queue(s,ui) {
  const lanes=s.queue_lanes||[], summary=s.summary;
  const tasks=s.ready_frontier||[];
  const active=tasks.filter(t=>(!ui.lane||ui.lane===t.lane)&&(!ui.tier||t.tier===ui.tier));
  const lane=lanes.find(l=>l.lane===ui.lane);
  const can=ui.enabled&&s.capabilities?.queue_action;
  const tiers=["P0_CRITICAL","P1_HIGH","P2_NORMAL","P3_OPPORTUNISTIC"];
  return `<section class="cp-panel" aria-labelledby="cp-queue"><div class="cp-between">
    <h2 id="cp-queue">Priority queue</h2>${can?btn("add","+ Add render"):""}</div>
    <div class="cp-row">${tag(n(summary.running_count)+" running",summary.running_count>0?"good":"")} ${tag(n(summary.queued_count)+" queued")}
    ${tag(n(summary.blocked_count)+" blocked","warn")}</div>
    <div class="cp-row">
      <select aria-label="Filter queue by lane" data-filter="lane">${option("","All lanes",ui.lane)}${lanes.map(l=>option(l.lane,l.lane+(l.paused?" · paused":""),ui.lane)).join("")}</select>
      <select aria-label="Filter queue by priority" data-filter="tier">${option("","All priorities",ui.tier)}${tiers.map(t=>option(t,t,ui.tier)).join("")}</select>
      ${lane&&can?btn("pause",lane.paused?"Resume dispatch":"Pause new dispatch",lane.lane):""}
    </div>
    <div class="cp-tasks">
      ${active.slice(0,ui.limit).map(t=>{
        const meta=lanes.find(l=>l.lane===t.lane)?.tasks?.find(x=>x.id===t.id)||t;
        const blocked=meta.skip_reasons || [];
        return `<article class="cp-task" data-task="${esc(t.id)}">
          <div class="cp-row"><strong class="cp-index">${text(t.slot_ref)}</strong>${tag(t.tier?.split("_")[0] || "—",t.tier?.startsWith("P0")?"warn":"")}
          <span>${text(t.lane)} · ${text(t.status)}</span></div>
          <h3>${text(t.title?.replace(/^\[(RUNNING|QUEUED)\]\s*/,""))}</h3>
          ${clipGuard(t,meta)}
          ${blocked.filter(x=>x?.code!=="sniff_first_required").map(x=>`<p class="cp-warning">${text([x.code?.replaceAll("_"," "),x.detail,x.blocking_id,...(x.blocking_ids||[])].filter(Boolean).join(" · "))}</p>`).join("")}
          <details><summary>${text(meta.eligibility||"Eligibility unreported")} · score ${n(t.priority_score)}</summary>
            <p>${text(t.summary)}</p><p>${text(t.provenance)} · RAM ${n(t.ram_gb," GiB")} · VRAM ${n(t.vram_gb," GiB")}</p>
            <div class="cp-row">${btn("trace","Lineage",t.id)}
            ${can&&t.status==="queued"?btn("bump","Bump to P0",t.id)+btn("cancel","Cancel queued",t.id):""}</div>
          </details>
        </article>`;
      }).join("") || "<p>No matching queue items.</p>"}
    </div>${active.length>ui.limit?btn("more","Show "+(active.length-ui.limit)+" more"):active.length>5?btn("less","Show fewer"):""}</section>`;
}

export function activity(s,ui) {
  const tab=ui.tab;
  const controls=[["models","Local models"],["quality","KV quality"],["bridge","Agent bridge"],["retro","Retro lineage"]];
  let body="";
  if(tab==="models") {
    const models=s.local_llms||[];
    body=`<div class="cp-models">${models.map(m=>{
      const resident=s.residents?.[m.name];
      return `<article><div class="cp-between"><b>${text(m.name)}</b>${tag(freshness(m.observed_utc).stale?"Stale":m.status)}</div>
      <p>${text(m.gpu_id||"Service")} · ${n(m.latency_ms," ms")} · ${timeLabel(m.observed_utc)}</p>
      ${resident?`<p>Resident · ${text(resident.state)} ${timeLabel(resident.updated_utc)}</p>`:""}
      <dl>${[["MeanGen",m.mean_gen],["MaxGen",m.max_gen],["Cutoffs",m.cutoffs],["C8 tok/s",m.c8_tps],["Overlap",m.overlap]].map(([k,v])=>`<div><dt>${k}</dt><dd>${n(v)}</dd></div>`).join("")}</dl>
      </article>`;
    }).join("")||"<p>No endpoint measurements reported.</p>"}</div>
    <p>— means no single measurement was reported. Configured slots are separate from observed overlap.</p>
    <h3>Benchmark receipts</h3>
    ${(s.benchmark_receipts||[]).map(r=>`<details class="cp-event">
       <summary>${text(r.title||r.id)} · ${text(r.lane)} · ${text(r.observed_utc||"Time unavailable")}</summary>
       <div class="cp-row">${tag("MeanGen "+n(r.mean_gen))}${tag("MaxGen "+n(r.max_gen))}${tag("Cutoffs "+n(r.cutoffs))}
       ${r.rates?.length?tag(r.rates.map(v=>n(v)).join(" / ")+" tok/s"):""}</div>
       <p>${text(r.summary)}</p>${btn("trace","Trace receipt",r.id)}</details>`).join("")}
    ${(s.recent_done||[]).filter(d=>!s.benchmark_receipts?.some(r=>r.id===d.id)&&/kvb3|e8p|pro.?kv|c8/i.test(d.title+" "+d.summary)).map(d=>
      `<article class="cp-event"><h3>${text(d.title)}</h3><p>${text(d.summary)}</p>${btn("trace","View source event",d.id)}</article>`).join("")}`;
  } else if(tab==="quality") {
    body=qualityView(s);
  } else if(tab==="bridge") {
    body=[...(s.bridge_feed||[])].reverse().map(m=>`<article class="cp-event"><div class="cp-between"><h3>${text(m.msg_id)} · event ${n(m.seq)}</h3>${text(m.observed_utc)}</div>
      <p>${text(m.summary)}</p>
      ${m.disposition?tag(m.disposition):ui.enabled&&s.capabilities?.bridge_action?`<div class="cp-row">${["acted","declined","superseded","deferred"].map(d=>btn("ack",d,m.msg_id,`data-seq="${Number(m.seq)}" data-disposition="${d}"`)).join("")}</div>`:""}
      </article>`).join("")||"<p>No messages reported.</p>";
    if(ui.enabled&&s.capabilities?.bridge_action) body=btn("message","Prepare message or control")+body;
  } else {
    const lineage=ui.trace?.lineage;
    const rows=ui.trace?.retro_recent||s.retro_recent||[];
    body=`<form id="cp-trace-form" class="cp-row"><label>Task ID <input name="task" required maxlength="160" value="${esc(ui.traceId||"")}"></label>
       <button class="cp-button">Trace</button>${btn("reset","Recent")}</form>
       ${lineage?`<p>${lineage.unknown_task?"Unknown task":(lineage.ancestors_to_task||[]).map(x=>text(x.title||x.id)).join(" → ")}</p>
       <p>Children · ${(lineage.children||[]).map(t=>text(t.id)).join(", ")||"None"} · Dependencies · ${text((lineage.depends_on||[]).join(", ")||"None")}</p>
       ${["cycle_detected","truncated","missing_parent"].filter(k=>lineage[k]).map(k=>tag(k,"warn")).join("")}`:""}
       ${[...rows].reverse().map(r=>`<article class="cp-event"><div class="cp-between"><h3>${text(r.title||r.task_id)}</h3>${btn("trace","Trace",r.task_id)}</div>
       <p>${text(r.ts_utc)} · ${text(r.event)} · ${text(r.provenance)} · ${n(r.elapsed_s," s")}</p><p>${text(r.decision_note||r.result_summary)}</p></article>`).join("")||"<p>No history available.</p>"}
       ${ui.trace?.next_cursor?btn("older","Older events",ui.trace.next_cursor):""}`;
  }
  return `<section class="cp-panel" id="cp-activity" aria-label="Lab activity">
     <div class="cp-tabs" role="group" aria-label="Activity view">${controls.map(([id,title])=>btn("tab",title,id,`aria-pressed="${id===tab}"`)).join("")}</div>
     <div>${body}</div></section>`;
}

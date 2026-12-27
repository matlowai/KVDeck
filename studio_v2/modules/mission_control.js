import { renderArcsHtml, renderTriageAndDonePanel } from "./cockpit_history.js";
/** Door 7 and Voice share one provider, selection and approval queue. */
import { toolbar, fleet, queue, activity, inbox, btn, text, nothingConnected, emptyPage } from "./cockpit_console.js";
import { createTheater } from "./cockpit_media.js";
import { createDialogs } from "./cockpit_dialogs.js";
import { briefing, freshness, mediaItems, speakable } from "./cockpit_tools.js";
import { api, requestJson } from "./api_client.js";
import { escapeHtml } from "./utils.js";
const TRIAGE_META = {
  A: { label: "Bucket A · Ship Now", pill: "pill-emerald" },
  B: { label: "Bucket B · Queue Next", pill: "pill-sky" },
  C: { label: "Bucket C · Hold / Probe", pill: "pill-amber" },
  D: { label: "Bucket D · Kill / Defer", pill: "pill-red" },
};
/** Defensive client-side `<think>` stripper (zero raw thinking traces in UI). */
export function stripThinkTracesClient(raw = "") {
  const s = String(raw ?? "");
  if (!s) return "";
  return s
    .replace(/<think\b[^>]*>[\s\S]*?<\/think>/gi, "")
    .replace(/<think\b[^>]*>[\s\S]*$/gi, "")
    .replace(/<\/think>/gi, "")
    .trim();
}
/** Pure helper: return display label & pill class for triage bucket A/B/C/D. */
export function formatTriageBucketMeta(bucket = "B") {
  return TRIAGE_META[String(bucket || "B").trim().toUpperCase()] || TRIAGE_META.B;
}
/** Pure helper: compute compact Mission Control summary counts from snapshot. */
export function summarizeMissionControlState(snapshot = null) {
  if (!snapshot || typeof snapshot !== "object") {
    return {
      providerName: "Unconfigured",
      providerId: "none",
      providerStatus: "empty",
      pendingInbox: 0,
      activeArcs: 0,
      readyCount: 0,
      doneCount: 0,
      triageCounts: { A: 0, B: 0, C: 0, D: 0 },
    };
  }
  const prov = snapshot.provider || {};
  const waiting = Array.isArray(snapshot.waiting_human) ? snapshot.waiting_human : [];
  const arcs = Array.isArray(snapshot.arcs) ? snapshot.arcs : [];
  const ready = Array.isArray(snapshot.ready_frontier) ? snapshot.ready_frontier : [];
  const done = Array.isArray(snapshot.recent_done) ? snapshot.recent_done : [];
  const buckets = snapshot.triage_board?.buckets || {};
  return {
    providerName: stripThinkTracesClient(prov.name || prov.id || "Plugin"),
    providerId: String(prov.id || "unknown"),
    providerStatus: String(prov.status || "live").toLowerCase(),
    pendingInbox: waiting.filter((w) => !w.resolved).length,
    activeArcs: arcs.filter((a) => !["done", "completed", "archived"].includes(String(a.status || "").toLowerCase())).length,
    readyCount: snapshot.summary?.queued_count ?? ready.length,
    doneCount: done.length,
    triageCounts: {
      A: Array.isArray(buckets.A) ? buckets.A.length : 0,
      B: Array.isArray(buckets.B) ? buckets.B.length : 0,
      C: Array.isArray(buckets.C) ? buckets.C.length : 0,
      D: Array.isArray(buckets.D) ? buckets.D.length : 0,
    },
  };
}
const shortSha = (sha) => (String(sha || "").trim() ? `sha256:${String(sha).trim().slice(0, 12)}` : "");
const cleanEsc = (val) => escapeHtml(stripThinkTracesClient(val));
export function createMissionControlController({ state, onRefreshLight, onOpen, a11y }) {
  const $ = id => document.getElementById(id);
  const root = $("mission-control-root"), plane = $("cp-overlay");
  const home = root.parentElement;
  const ui = { mode:"console", tab:"models", selected:null, lane:"", tier:"", overlay:false, limit:5 };
  let current, schema, version=0, liveError="", lastFocus, refreshTimer, proposalBusy=false;
  let mediaId, compareId, frontier;
  const visible=()=>state.activeDoor==="mission-control"||ui.overlay;
  const pid=()=>current?.provider?.id;
  function announce(msg, urgent=false) {
    const clean=speakable(msg);
    const target=$(urgent?"cp-alert":"cp-status");
    if(target) target.textContent=clean;
    if(urgent) a11y()?.playEarcon("error");
  }
  function fail(err) {
    announce(err.payload?.spoken_summary || err.error || err.message || "Cockpit unavailable",true);
  }
  function refocus() { (root.querySelector("#cp-inbox") || root.querySelector("button"))?.focus({preventScroll:true}); }
  const dialogs=createDialogs({current:()=>current,manifest:()=>schema,announce,
    restored:refocus,reload:async applied=>{
      if (applied) ui.selected=null;
      await Promise.allSettled([onRefreshLight?.(),applied?refresh():null]);
      renderPending();
    }});
  const theater=createTheater({provider:pid,propose:confirmAction,announce});
  function updateSidebarBadge(snap) {
    const pending=snap.waiting_human?.filter(w=>!w.resolved&&!w.deferred).length;
    const badge=$("mission-control-inbox-badge");
    badge.textContent=Number.isFinite(pending)?String(pending):"—";
    badge.classList.toggle("is-hidden",pending===0);
  }
  function renderPending() {
    const p=dialogs.getPending();
    const approvals=(state.studioState?.pendingApprovals||[]).filter(x=>x.cockpit&&x.status==="pending"&&x.expires_at*1000>Date.now());
    if(p && !approvals.some(x=>x.id===p.id) && p.expires_at*1000>Date.now()) approvals.push(p);
    const tray=$("cp-tray");
    if(!tray)return;
    tray.hidden=!approvals.length;
    tray.innerHTML=approvals.map(x=>btn("review","Review · "+speakable(x.target),x.id)).join("");
    tray.querySelectorAll("button").forEach((button,i)=>button.onclick=()=>dialogs.confirm(approvals[i]));
  }
  function restoreDrafts() {
    for(const input of root.querySelectorAll("[data-draft]")) {
      const val=dialogs.drafts.get(pid()+":"+input.dataset.draft);
      if(val!==undefined) input.value=val;
    }
  }
  function updateClock() {
    for(const el of root.querySelectorAll("[data-cp-time]")) {
      const age=freshness(el.dataset.cpTime);
      el.textContent=age.label;
      el.classList.toggle("cp-warning",age.stale);
    }
    for(const el of root.querySelectorAll("[data-cp-seen]"))
      el.classList.toggle("is-old",freshness(el.dataset.cpSeen).stale);
  }
  async function refresh(providerId=pid(),background=false) {
    const ticket=++version;
    try {
      const next=await api.getMissionControlSnapshot(providerId);
      if(ticket!==version) return current;
      if(!next?.ok||!next.provider||!Array.isArray(next.waiting_human)) throw Error("No usable cockpit snapshot.");
      updateSidebarBadge(next);
      if(background && current && (ui.mode==="media"||root.contains(document.activeElement)||
        document.querySelector("dialog[open]")||root.querySelector("details[open]"))) {
        if(next.revision!==current.revision) announce("Updated evidence available. Refresh to review.");
        return current;
      }
      if(current && pid()!==next.provider.id) {
        mediaId=compareId=frontier=ui.trace=ui.traceId=ui.selected=null;
        ui.lane=ui.tier="";
      }
      current=state.missionControl=next;
      liveError="";
      if(visible()) await render();
      return current;
    } catch(err) {
      if(ticket!==version) return current;
      liveError=speakable(err.message);
      if(!background || !current) await render();
      announce("Refresh failed. "+liveError,true);
      return null;
    }
  }
  async function snapshot(providerId) {
    if(!current||liveError||providerId&&providerId!==pid()) await refresh(providerId);
    if(!current||liveError||providerId&&providerId!==pid())throw Error("Reconnect to the requested provider.");
    return current;
  }
  function close() {
    theater.release();
    if(ui.overlay){
      ui.overlay=false;
      home.append(root);
      plane.close();
      lastFocus?.focus();
    }
    ui.mode="console";
  }
  function overlay() {
    if(!ui.overlay) {
      lastFocus=document.activeElement;
      ui.overlay=true;
      plane.append(root);
      plane.showModal();
    }
    plane.dataset.mode=ui.mode;
  }
  async function render(autoPlay=false) {
    theater.release();
    const s=current;
    if(!s) {
      root.innerHTML=`<p role="status">${text(liveError||"Waiting for a snapshot")}</p>${btn("refresh","Retry")}${ui.overlay?btn("close","Close"):""}`;
      return;
    }
    if(!ui.overlay && nothingConnected(s)) {
      root.innerHTML=emptyPage(s);
      return;
    }
    const focused=document.activeElement;
    const prior=focused?.dataset;
    const candidates=s.waiting_human.filter(x=>!x.resolved);
    if(ui.selected!==false && !candidates.some(x=>x.decision_id===ui.selected)) ui.selected=candidates.find(x=>!x.deferred)?.decision_id || null;
    ui.micMuted=state.micMuted;
    ui.enabled=Boolean(schema && s.revision && !liveError && s.provider.status==="live");
    ui.muted=!a11y()?.getPrefs()?.earconsEnabled;
    const compact=ui.mode==="compact";
    const detail=ui.mode==="media" ? '<div id="cp-theater"></div>' :
      fleet(s,compact)+`<div class="cp-layout">${inbox(s,ui)}${compact?"":queue(s,ui)}</div>`+
      (compact?"":activity(s,ui)+`<details class="cp-panel cp-legacy">
       <summary>Goal ancestry, triage &amp; receipts</summary>${renderArcsHtml(s.arcs||[])}
       ${renderTriageAndDonePanel(s.triage_board||{},s.recent_done||[],formatTriageBucketMeta)}</details>
       <section class="cp-panel"><div class="cp-between"><h2>Frontier memory</h2>
       ${btn("frontier","Preview L0","","id=\"btn-mc-copy-l0\"")}</div><div id="cp-l0"></div></section>`);
    root.dataset.mode=ui.mode;
    root.innerHTML=toolbar(s,ui)+
      '<div id="cp-status" role="status" aria-live="polite" aria-atomic="true"></div><div id="cp-alert" role="alert"></div>'+
      '<div id="cp-tray" class="cp-row" role="region" aria-label="Pending human confirmation"></div>'+
      (ui.enabled?"":`<p class="cp-notice">${text(liveError || "Read-only · waiting for a compatible provider and tool manifest.")}</p>`)+detail;
    if(ui.overlay) plane.dataset.mode=ui.mode;
    renderPending();
    restoreDrafts();
    if(prior?.cp) [...root.querySelectorAll("[data-cp]")].find(b=>b.dataset.cp===prior.cp&&b.dataset.id===prior.id)?.focus({preventScroll:true});
    if(ui.mode==="media") {
      const result=await theater.mount($("cp-theater"),s,mediaId,compareId,autoPlay);
      restoreDrafts();
      return result;
    }
  }
  async function focus(mode="console",ref,door) {
    if(door && !["voice","mission_control"].includes(door)) {
      if(state.voiceModeActive) throw Error("Close Voice explicitly before switching workspaces.");
      return onOpen(door);
    }
    if(door==="voice"&&!state.voiceModeActive)throw Error("Start Voice first.");
    ui.mode=mode;
    if(state.voiceModeActive) overlay();
    else if(state.activeDoor!=="mission-control") onOpen();
    const s=await snapshot();
    if(ref) {
      const file=mediaItems(s).find(x=>x.artifact_id===ref);
      if(file) { mediaId=ref;compareId=null;ui.mode="media"; }
      else if(s.waiting_human.some(w=>w.decision_id===ref&&!w.resolved)) {ui.selected=ref;if(ui.mode==="media")ui.mode="console";}
      else if(s.ready_frontier.some(t=>t.id===ref)) {ui.mode="console";ui.lane=ui.tier="";ui.limit=Infinity;}
      else throw Error("Requested item unavailable.");
    }
    await render();
    const target=[...root.querySelectorAll("[data-case],[data-task]")].find(x=>ref&&[x.dataset.case,x.dataset.task].includes(ref));
    const node=target?.querySelector("button,summary") || root.querySelector('[data-cp="mode"][aria-pressed=true]');
    node?.focus();
    announce(ui.mode+" view");
  }
  async function inspect(media,play=false) {
    mediaId=media.artifact_id;
    compareId=null;
    ui.mode="media";
    if(state.voiceModeActive) overlay();
    else if(!visible()) onOpen();
    return render(play);
  }
  async function propose(name,args) {
    const p=await dialogs.prepare(name,args);
    dialogs.setPending(p);
    renderPending();
    announce(p.spoken_summary);
    return {ok:true,needs_confirmation:true,approval_id:p.id,call_id:p.call_id,args_sha256:p.args_sha256,
      expires_at:p.expires_at,spoken_summary:p.spoken_summary,status:"pending_approval"};
  }
  async function confirmAction(name,args) {
    if(proposalBusy)return;
    proposalBusy=true;
    try { dialogs.confirm(await dialogs.prepare(name,args)); }
    finally { proposalBusy=false; }
  }
  async function retro(taskId,last=25,cursor) {
    const q=new URLSearchParams({provider:pid(),last:String(last)});
    if(taskId)q.set("task_id",taskId);
    if(cursor)q.set("cursor",cursor);
    return requestJson("/api/mission_control/retro?"+q);
  }
  async function trace(taskId,cursor) {
    ui.tab="retro";ui.traceId=taskId;
    ui.trace=await retro(taskId,25,cursor);
    await render();
    $("cp-activity")?.scrollIntoView({block:"nearest"});
  }
  function describe() {
    if(!visible()||!current)return false;
    const message=briefing(current);
    announce(message);
    if(state.voiceModeActive && state.audioWs?.readyState===1 && !state.voiceLiveStreaming) {
      state.audioWs.send(JSON.stringify({type:"tool_event",tool_name:"cockpit.briefing",arguments:{provider_id:pid()},safe_on_barge_in:true}));
    }
    return true;
  }
  function frontierView() {
    const el=$("cp-l0");
    if(!el || !frontier) return;
    el.innerHTML=`<p>${nTokens(frontier)} · ${shortSha(frontier.sha256)}</p>
      <pre class="mc-l0-code">${cleanEsc(frontier.markdown)}</pre>
      <div class="cp-row">${btn("copy","Copy text")}${ui.enabled&&frontier.within_budget?btn("mount","Review T1 mount")+btn("hot","Review T2 mount"):""}</div>`;
  }
  function nTokens(brick) {return Number.isFinite(brick.estimated_tokens)?brick.estimated_tokens+" estimated tokens":"Size unknown";}
  async function act(b) {
    const {cp,id,choice,verdict,disposition,seq}=b.dataset;
    if(cp==="close")return close();
    if(cp==="refresh")return refresh();
    if(cp==="mode")return focus(id);
    if(cp==="brief")return describe();
    if(cp==="mic"){$("btn-voice-mute")?.click();b.textContent=state.micMuted?"Unmute mic":"Mute mic";return;}
    if(cp==="models"||cp==="quality") {
      ui.tab=cp;
      await render();
      $("cp-activity")?.querySelector('[aria-pressed="true"]')?.focus();
      return;
    }
    if(cp==="more"||cp==="less"){ui.limit=cp==="more"?Infinity:5;await render();root.querySelector('[data-cp="more"],[data-cp="less"]')?.focus();return;}
    if(cp==="mute") {
      a11y()?.setEarconsEnabled(ui.muted);ui.muted=!ui.muted;
      b.textContent=ui.muted?"Sound off":"Sound on";return;
    }
    if(cp==="case"){ui.selected=ui.selected===id?false:id;return render();}
    if(cp==="decision") {
      const item=current.waiting_human.find(w=>w.decision_id===id);
      return confirmAction("cockpit.resolve_inbox",{decision_id:id,choice,rationale:b.closest("article").querySelector("input").value,
        item_version:item.decision_version,...(item.evidence_sha256?{evidence_sha256:item.evidence_sha256}:{})});
    }
    if(cp==="inspect")return inspect(mediaItems(current).find(a=>a.artifact_id===id));
    if(cp==="play")return theater.play();
    if(cp==="pause-media")return theater.pause();
    if(cp==="rate")return theater.rate(b);
    if(cp==="renew")return refresh();
    if(cp==="tab"){ui.tab=id;ui.trace=null;ui.traceId=null;return render();}
    if(cp==="trace")return trace(id);
    if(cp==="older")return trace(ui.traceId,id);
    if(cp==="reset")return trace("");
    if(cp==="message"||cp==="add")return dialogs.form(cp);
    if(cp==="ack"){
      const msg=current.bridge_feed.find(m=>m.msg_id===id&&m.seq===Number(seq));
      return confirmAction("cockpit.agent_bridge",{action:"ack",msg_id:id,seq:msg.seq,content_digest:msg.content_digest,disposition});
    }
    if(cp==="bump"||cp==="cancel"||cp==="pause") {
      const args=cp==="pause"?{action:current.queue_lanes.find(l=>l.lane===id)?.paused?"resume_dispatch":"pause_new_dispatch",lane:id}:
        cp==="bump"?{action:"bump",item_id:id,tier:"P0_CRITICAL",score:Math.max(950,current.ready_frontier.find(t=>t.id===id).priority_score)}:
        {action:"cancel_queued",item_id:id};
      return confirmAction("cockpit.reprioritize_item",args);
    }
    if(cp==="frontier"){frontier=await api.getMissionControlL0Brick(pid());frontierView();return;}
    if(cp==="copy"){await navigator.clipboard.writeText(frontier.markdown);announce("Frontier copied.");return;}
    if(cp==="mount"||cp==="hot")return confirmAction("cockpit.mount_l0_brick",
      {expected_sha256:frontier.sha256,tier:cp==="hot"?"T2":"T1",expected_bus_revision:state.studioState.busRevision});
  }
  function wire() {
    plane.addEventListener("cancel",e=>{e.preventDefault();close();});
    $("cp-voice-open").onclick=()=>focus("compact").catch(fail);
    root.addEventListener("input",e=>{
      if(e.target.dataset.draft) dialogs.drafts.set(pid()+":"+e.target.dataset.draft,e.target.value);
    });
    root.addEventListener("change",e=>{
      const el=e.target;
      if(el.id==="mc-provider-select")return void refresh(el.value);
      if(el.dataset.filter){ui.limit=5;ui[el.dataset.filter]=el.value;render().then(()=>root.querySelector('[data-filter="'+el.dataset.filter+'"]')?.focus()).catch(fail);}
      if(el.dataset.player){
        [mediaId,compareId]=theater.selection();
        if(el.dataset.player==="a")mediaId=el.value;else compareId=el.value;
        render().catch(fail);
      }
    });
    root.addEventListener("click",e=>{
      const z=e.target.closest("[data-zoom]");
      if(z)return theater.zoom(z.dataset.zoom);
      const b=e.target.closest("[data-cp]");
      if(b&&e.isTrusted)act(b).catch(fail);
    });
    root.addEventListener("submit",e=>{
      if(e.target.id==="cp-trace-form"){e.preventDefault();trace(e.target.elements.task.value).catch(fail);}
    });
    root.addEventListener("keydown",e=>{
      if(e.isComposing || e.altKey||e.metaKey||e.ctrlKey||e.target.closest("input,textarea,select,[contenteditable],video,audio"))return;
      if(["1","2","3"].includes(e.key)) {e.preventDefault();focus(["compact","console","media"][Number(e.key)-1]).catch(fail);}
      if(["j","k"].includes(e.key.toLowerCase())){
        const buttons=[...root.querySelectorAll('[data-cp="case"]')].filter(b=>b.offsetWidth);
        if(!buttons.length)return;
        e.preventDefault();
        const from=buttons.indexOf(e.target.closest("article")?.querySelector('[data-cp="case"]'));
        buttons[(from+(e.key.toLowerCase()==="j"?1:-1)+buttons.length)%buttons.length].focus();
      }
    });
    clearInterval(refreshTimer);
    refreshTimer=setInterval(()=>{
      if(!visible()||document.hidden)return;
      updateClock();refresh(pid(),true).catch(fail);
    },30000);
  }
  return {wire,render,refresh,updateSidebarBadge,describe,snapshot,focus,inspect,retro,propose,close,renderPending,
    mode:()=>ui.mode,contactSheet:theater.contactSheet,
    setManifest(m){schema=m;if(current&&visible())render().catch(fail);},
    toolEvent(e){
      const r=e.result;
      if(r?.needs_confirmation){dialogs.setPending(r);renderPending();}
      if(r?.spoken_summary)announce(r.spoken_summary,!r.ok&&!r.needs_confirmation);
      if(r?.ok && e.tool_name==="cockpit.briefing" && r.spoken_summary && state.voiceModeActive && state.audioWs?.readyState===1 && !state.voiceLiveStreaming)
        state.audioWs.send(JSON.stringify({type:"test_mouth",text:speakable(r.spoken_summary)}));
    }};
}

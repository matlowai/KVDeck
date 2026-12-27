/** Read-only scheduler and receipt presentation. No device or scheduler commands. */
import { escapeHtml as esc } from "./utils.js";
import { speakable } from "./cockpit_tools.js";

const safe = value => esc(speakable(value));
const number = n => Number.isFinite(n) && n >= 0 ? n.toLocaleString("en-US", { maximumFractionDigits:2 }) : "—";
const clipCount = n => Number.isSafeInteger(n) && n > 0 ? String(n) : "—";
/** A name as its source writes it, in words: `ship_focus` is "Ship focus". */
export const named = key => { const s=String(key||"").replaceAll("_"," ").trim(); return s ? s[0].toUpperCase()+s.slice(1) : ""; };
const labels = ["PROMOTE","HIDDEN_WIN_RESCUED","TRUE_KILL"];

export function dispatchContext(snapshot) {
  const f = snapshot.focus || {};
  const residents = Object.entries(snapshot.residents || {}).sort((a,b) =>
    String(a[1].lane).localeCompare(String(b[1].lane)));
  const arcs = Array.isArray(f.arcs) ? f.arcs : null;
  if (!residents.length && !Object.keys(f).length) return ""; // the source says nothing about it
  const shield = typeof f.p0_ram_shield === "boolean" ? `<div>P0 RAM shield <b>${f.p0_ram_shield ? "On" : "Off"}</b></div>` : "";
  const mode = safe(named(f.mode)) || "Unreported";
  const updated = utc => Number.isFinite(Date.parse(utc))
    ? `<time datetime="${esc(utc)}" title="${esc(utc)}">Updated ${safe(utc.replace("T"," ").replace("Z"," UTC"))}</time>`
    : "Update time unavailable";
  return `<section aria-label="Dispatch context" class="cp-context">
    <article class="cp-focus">
      <h3>Focus mode</h3>
      <strong>${mode}</strong>
      ${shield}
      <details><summary>${arcs ? arcs.length ? "Focus arcs · "+arcs.length : "No focus arcs" : "Arcs unavailable"} · Details</summary>
        ${arcs?.length?`<ul>${arcs.map(a=>`<li>${safe(a)}</li>`).join("")}</ul>`:""}
        <p>${safe(f.note || "No operator note reported.")}</p>${updated(f.updated_utc)}
      </details>
    </article>
    <div class="cp-services"><h3>GPU residents <small>Declared footprint · GB</small></h3>
    ${residents.length?residents.map(([name,r])=>{
      const state=String(r.state||"unreported").toLowerCase();
      const port=Number.isInteger(r.port)&&r.port>0&&r.port<=65535?`:${r.port}`:"";
      const title=r.service_name||name;
      return `<details class="cp-resident">
        <summary><span class="cp-service"><b>${safe(title)}</b> ${port}</span>
          <span>${safe(r.lane||"Lane unknown")}</span>
          <span class="cp-tag ${state==="evicted"?"warn":state==="resident"?"info":""}">${safe(state)}</span>
          <span class="cp-footprint">VRAM <b>${number(r.vram_gb)}</b> · RAM <b>${number(r.ram_gb)}</b></span>
        </summary>
        <p>${safe(name)} · ${port?"Port "+r.port:"Port unavailable"} · ${updated(r.updated_utc)}</p>
      </details>`;
    }).join(""):'<p>Waiting for the resident service list.</p>'}
    </div>
  </section>`;
}

export function clipGuard(task, laneTask) {
  const item = {...task,...laneTask};
  if(item.provenance!=="live_render") return "";
  const requested=clipCount(item.requested_clip_budget);
  const effective=clipCount(item.effective_clip_budget);
  const limit=clipCount(item.clip_budget);
  const needsCheck=item.sniff_first_required===true ||
    [task,laneTask].some(t=>t?.skip_reasons?.some(s=>s?.code==="sniff_first_required"));
  const facts=[];
  if(requested!=="—") facts.push(`Requested ${requested}`);
  if(effective!=="—") facts.push(`Effective ${effective}`);
  if(item.sniff_clamped===true) facts.push("Clamped");
  if(item.sniff_passed_id) facts.push("Linked check · "+safe(item.sniff_passed_id));
  if(item.operator_multi_clip_approved===true) facts.push("Multi-clip approval recorded");
  if(needsCheck) facts.push("One-clip check required before scaling");
  else if(item.sniff_first_required===false) facts.push("No one-clip check required");
  return `<div class="cp-guard"><b>Clip budget · ${limit}</b>${facts.length?" · "+facts.join(" · "):""}</div>`;
}

export function qualityView(s) {
  const rows=(s.quality_receipts||[]).filter(r=>labels.includes(r.label)&&r.excerpt&&r.id);
  const unique=new Set(rows.map(r=>r.id)).size;
  const counts=labels.map((label,i)=>{
    const count=new Set(rows.filter(r=>r.label===label).map(r=>r.id)).size;
    return `<span class="cp-tag ${["good","info","warn"][i]}">${label} · ${count}</span>`;
  });
  if(!rows.length) return '<p>No explicit KV-quality verdicts in the available receipts.</p>';
  return `<div class="cp-row cp-verdicts">${counts.join("")}</div>
    <p>${unique} receipts. Each badge identifies a reported finding. One receipt may compare several approaches.</p>
    ${[...new Set(rows.map(r=>r.id))].map(id=>{
      const group=rows.filter(r=>r.id===id);
      return `<details class="cp-event"><summary>${safe(group[0].title||id)}</summary>
        <p>${safe(id)} · ${safe(group[0].observed_utc||"Time unavailable")}</p>
        ${group.map(row=>`<p><strong>${row.label}</strong> · ${safe(row.excerpt)}</p>`).join("")}
        <button type="button" class="cp-button" data-cp="trace" data-id="${esc(id)}">Trace receipt</button>
      </details>`;
    }).join("")}`;
}

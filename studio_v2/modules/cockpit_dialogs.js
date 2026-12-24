import { escapeHtml as esc } from "./utils.js";
import { api, requestJson } from "./api_client.js";
import { text, btn, renderLanes } from "./cockpit_console.js";
import { speakable } from "./cockpit_tools.js";

export function createDialogs({ current, manifest, announce, reload, restored }) {
  const drafts = new Map();
  let pending;
  function open(title, markup, submit, action, dismiss) {
    const previous=document.activeElement;
    const dialog=document.createElement("dialog");
    dialog.className="cp-dialog";
    dialog.setAttribute("aria-labelledby","cp-dialog-title");
    dialog.innerHTML=`<form><h2 id="cp-dialog-title">${text(title)}</h2>${markup}
      <p role="alert"></p><div class="cp-row">
      <button type="button" class="cp-button" autofocus>Cancel</button>
      <button type="submit" class="cp-button cp-primary">${text(submit)}</button></div></form>`;
    const form=dialog.querySelector("form");
    let busy=false;
    function cancel() {
      if (busy) return;
      dialog.close();
      dismiss?.().catch(err=>announce(err.message,true));
    }
    form.querySelector("[type=button]").onclick=cancel;
    dialog.oncancel=e=>{e.preventDefault();cancel();};
    dialog.onclose=()=>{
      dialog.remove();
      if(previous?.isConnected) previous.focus();
      else restored();
    };
    form.onsubmit=async e=>{
      e.preventDefault();
      if(busy||!e.isTrusted) return;
      busy=true;
      form.querySelectorAll("button").forEach(b=>{b.disabled=true;});
      try {
        const next=await action(Object.fromEntries(new FormData(form)));
        dialog.close();
        if(next) next();
      } catch(err) {
        busy=false;
        form.querySelector("[role=alert]").textContent=speakable(err.message);
        form.querySelectorAll("button").forEach(b=>{b.disabled=false;});
      }
    };
    document.body.append(dialog);
    dialog.showModal();
    return dialog;
  }

  async function prepare(name,args) {
    const s=current();
    if(!s?.revision || !manifest()?.capabilities?.bound_approvals)
      throw Error("The provider does not support confirmed operations.");
    const input={...args,provider_id:s.provider.id,idempotency_key:args.idempotency_key||crypto.randomUUID()};
    if(name==="cockpit.resolve_inbox"||name==="cockpit.reprioritize_item"){
      input.if_revision??=s.revision;
    }
    const p=await requestJson("/api/mission_control/cockpit/prepare",{method:"POST",body:{name,arguments:input}});
    if(!p.needs_confirmation || !p.approval_id || !p.call_id || !p.args_sha256)
      throw Error("The server did not return a bound preview.");
    return p;
  }
  function confirm(p) {
    const a=p.arguments||{};
    const title=p.target||a.decision_id||a.item_id||a.artifact_id||a.lane||a.target;
    const action=a.choice||a.verdict||a.action||"mount";
    const confirmation=({accept:"Approve decision",reject:"Reject decision",defer:"Defer decision",
      pass:"Record pass",fail:"Record failure",flag:"Flag for review",mount:"Mount frontier",
      bump:"Change priority",cancel_queued:"Cancel queued job",add_render:"Queue render",
      pause_new_dispatch:"Pause new dispatch",resume_dispatch:"Resume dispatch",
      ack:"Record disposition",steer:"Request steering",interrupt:"Request interruption",
      follow_up:"Request follow-up"})[action]||"Confirm";
    const details=Object.entries(a).filter(([k])=>!["idempotency_key","list_id"].includes(k)).map(([k,v])=>
      `<div><dt>${esc(k.replaceAll("_"," "))}</dt><dd>${text(Array.isArray(v)?v.join(", "):v)}</dd></div>`).join("");
    const kind=({"cockpit.resolve_inbox":"decision","cockpit.rate_media":"media rating",
      "cockpit.agent_bridge":"agent request","cockpit.mount_l0_brick":"frontier mount"})[p.tool_name] || "queue change";
    const prefix=p.tool_name==="cockpit.rate_media"?"Rate the file only. This leaves its gate open.":
      p.tool_name==="cockpit.resolve_inbox"?"This records a human decision and can notify a worker.":
      p.tool_name==="cockpit.agent_bridge"?"This records a request for the agent. Delivery is separate.":
      p.tool_name==="cockpit.mount_l0_brick"?"Save and mount one verified frontier file.":"Queued work only. Running jobs continue.";
    const dialog=open("Confirm "+kind,`<p class="cp-notice">${text(prefix)}</p>
      <h3>${text(title)}</h3><dl>${details}</dl><label class="cp-check"><input type="checkbox" required> I reviewed this target and action</label>`,
      confirmation,async()=>{
        if(Date.now()>=p.expires_at*1000) throw Error("Confirmation expired. Close and review again.");
        await decide(p,true);
      },()=>decide(p,false));
    return dialog;
  }
  async function decide(p,approved) {
    const approvalId=p.approval_id||p.id;
    let message="";
    try {
      const res=await api.resolveApproval({approvalId,approved,callId:p.call_id,argsSha256:p.args_sha256});
      if(!res.ok || res.approval_id!==approvalId || (approved&&!res.receipt?.ok)) throw Error("No matching receipt. Refresh before retrying.");
      const r=res.receipt;
      const status=!approved?"Proposal dismissed. No action taken.":
        r.status==="mounted"?"Frontier mounted in "+r.tier:
        r.applied_local===true?"Queue file updated. Awaiting scheduler refresh.":
        r.applied_local===false?"Request recorded. No local queue update.":
        r.delivery_state==="decision_recorded"?"Recorded. Worker delivery unconfirmed.":"Recorded. Check the latest snapshot.";
      message=status;
      if(approved && p.arguments?.decision_id) drafts.delete(p.arguments.provider_id+":reason-"+p.arguments.decision_id);
    } finally {
      pending=null;
      await reload(approved);
      if (message) announce(message);
    }
  }
  function form(kind) {
    const defs=manifest().tools.find(t=>t.name==="cockpit.reprioritize_item").inputSchema.properties;
    const select=(key,values)=>`<label>${esc(key)}<select name="${key}">${values.map(x=>`<option>${esc(x)}</option>`).join("")}</select></label>`;
    const note=(key)=>`<label>Note<textarea name="${key}" maxlength="512" required></textarea></label>`;
    const add=kind==="add";
    const html=add?`
      <label>Render title<input name="title" required maxlength="200"></label>
      ${renderLanes(current()).length?select("lane",renderLanes(current())):`<label>lane<input name="lane" required maxlength="64"></label>`}${select("template",defs.template.enum)}
      <label>RAM · GiB<input name="ram_gb" required type="number" step="0.1" min="0" max="256"></label>
      <label>VRAM · GiB<input name="vram_gb" required type="number" step="0.1" min="0" max="192"></label>
      <label>Dependencies · comma-separated IDs<input name="depends_on"></label>${note("notes")}`:
      `${select("action",["follow_up","steer","interrupt"])}
       <label>Agent<input name="target" maxlength="64" required></label>
       <label>Worker ID for steer or interrupt<input name="worker_id" maxlength="128"></label>
       <label>Task ID for steer or interrupt<input name="task_id" maxlength="160"></label>${note("note")}`;
    const snapshot=current();
    open(add?"Queue a critical render":"Agent request",html,"Review",async a=>{
      if(snapshot.revision!==current().revision) throw Error("The snapshot changed. Review the new queue.");
      if(add) {
        Object.assign(a,{action:"add_render",tier:"P0_CRITICAL",provenance:"live_render",
          ram_gb:Number(a.ram_gb),vram_gb:Number(a.vram_gb),depends_on:a.depends_on.split(",").map(x=>x.trim()).filter(Boolean)});
      } else if(a.action==="follow_up") {
        delete a.worker_id;delete a.task_id;
      } else {
        if(!a.task_id||!a.worker_id) throw Error("Supply both worker and task IDs.");
        a.generation=snapshot.generation;
      }
      const preview=await prepare(add?"cockpit.reprioritize_item":"cockpit.agent_bridge",a);
      return ()=>confirm(preview);
    });
  }
  return { prepare, confirm, decide, form, drafts,
    setPending(p){pending=p;}, getPending:()=>pending };
}

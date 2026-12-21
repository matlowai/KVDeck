/** Scoped playback. Retain the player nodes across refreshes and approval dialogs. */
import { requestJson } from "./api_client.js";
import { escapeHtml as esc } from "./utils.js";
import { text, btn, tag } from "./cockpit_console.js";
import { mediaItems } from "./cockpit_tools.js";

const playable = a => /^(video|audio|image)\//.test(a.media_type);
const versionKey = a => [a.artifact_id,a.version,a.sha256].join(":");

export function createTheater({ provider, propose, announce }) {
  let generation = 0, host, selected = [], media = [], session;
  const players = () => [...(host?.querySelectorAll("video,audio") || [])];
  function pause() { for (const el of players()) el.pause(); }
  function release() {
    ++generation;
    for (const el of players()) {
      el.pause();
      el.removeAttribute("src");
      el.load();
    }
    host = null;
  }
  async function selector(file) {
    const pid = provider();
    if (session?.provider_id!==pid || Date.parse(session.expires_utc)-Date.now()<15000 ||
        !session?.selectors?.some(s=>versionKey(s)===versionKey(file))) {
      const res=await requestJson("/api/mission_control/media/session",{method:"POST",body:{provider_id:pid}});
      if(!res.ok || provider()!==pid || !Array.isArray(res.selectors)) throw Error("Media session unavailable.");
      session=res;
    }
    const item=session.selectors.find(s=>versionKey(s)===versionKey(file));
    if(!item) throw Error("Media changed or is unavailable. Refresh and select it again.");
    const u=new URL(item.url,location.origin);
    if(u.origin!==location.origin||u.pathname!=="/api/mission_control/media"||u.searchParams.has("token")||
       u.searchParams.get("artifact_id")!==file.artifact_id||u.searchParams.get("version")!==file.version) {
      throw Error("Invalid media selector.");
    }
    return u.href;
  }
  async function contactSheet(sheet) {
    if(sheet.media_type!=="image/png" || !(sheet.size_bytes>0&&sheet.size_bytes<=1500000))
      throw Error("Open the original PNG in Theater. The inline preview limit is 1.5 MB.");
    const response=await fetch(await selector(sheet),{cache:"no-store"});
    if(!response.ok||response.headers.get("Content-Type")?.split(";")[0]!=="image/png"||
       response.headers.get("ETag")!=='"'+sheet.sha256+'"') throw Error("Contact sheet version unavailable.");
    const blob=await response.blob();
    if(blob.size!==sheet.size_bytes) throw Error("Contact sheet size changed.");
    const header=new DataView(await blob.slice(0,24).arrayBuffer());
    if(header.byteLength<24||header.getUint32(0)!==0x89504e47||header.getUint32(4)!==0x0d0a1a0a||
       header.getUint32(16)*header.getUint32(20)>16000000) throw Error("Unsupported contact sheet.");
    return new Promise((resolve,reject)=>{
      const reader=new FileReader();
      reader.onload=()=>resolve(reader.result);
      reader.onerror=()=>reject(Error("Preview could not be read."));
      reader.readAsDataURL(blob);
    });
  }
  function metrics(a) {
    const rows=(a.metrics||[]).filter(m=>m?.name&&m.value!==null&&m.value!==undefined);
    return rows.length?`<dl>${rows.map(m=>`<div><dt>${text(m.name)}</dt><dd>${text(m.value)} ${text(m.unit||"")} ${text(m.verdict||"")}</dd></div>`).join("")}</dl>`:
      "<p>No quantitative observations attached.</p>";
  }
  function column(a,index) {
    const label = (index?"B":"A")+" · "+a.display_name;
    const kind=a.media_type.split("/")[0];
    const content=kind==="image"?
      `<button type="button" class="cp-image" data-zoom="${index}" aria-label="Inspect ${text(label)} at original size"><img alt="${text(a.alt_text||label)}"></button>`:
      `<${kind} controls preload="metadata" aria-label="${text(label)}" ${index?"muted":""}></${kind}>`;
    return `<article class="cp-panel" data-column="${index}">
      <h3>${text(label)}</h3>${content}
      <p data-play-state role="status">Requesting verified media…</p>
      <p>${text(a.media_type)} · ${tag(a.sha256?.slice(0,12)||"No digest")}</p>
      ${metrics(a)}
      <p>${a.caption_ref||a.transcript_ref?"Companion available in the evidence list.":"No captions or transcript supplied."}</p>
      <label class="cp-label">Review note for ${index?"B":"A"}<input maxlength="512" data-draft="rating-${esc(a.artifact_id)}"></label>
      <div role="group" aria-label="Rate ${text(label)}" class="cp-row">${["pass","fail","flag"].map(v=>btn("rate",v[0].toUpperCase()+v.slice(1),a.artifact_id,`data-verdict="${v}" disabled`)).join("")}</div>
      <p>Rating this artifact leaves the decision open.</p>
    </article>`;
  }
  function status(msg) {
    const el=host?.querySelector("[data-transport]");
    if(el) el.textContent=msg;
  }
  async function play() {
    const list=players();
    if(!list.length || list.some(p=>!p.src||p.error)) throw Error("Select available audio or video first.");
    const t=list[0].currentTime;
    try {
      await Promise.all(list.map(p=>{p.currentTime=t;return p.play();}));
      status(list.length===2?"Playing together · shared clock":"Playing");
    } catch {
      pause();
      status("Playback paused. Use the native player controls.");
      throw Error("Playback needs a user gesture or a supported codec.");
    }
  }
  function bindPlayer(node,el,a) {
    const ready=msg=>{
      node.querySelector("[data-play-state]").textContent=msg;
      node.querySelectorAll("[data-verdict]").forEach(b=>{b.disabled=false;});
    };
    el.addEventListener("error",()=>{
      pause();
      node.querySelectorAll("[data-verdict]").forEach(b=>{b.disabled=true;});
      node.querySelector("[data-play-state]").textContent="Media unavailable. Reload the evidence to renew access.";
    });
    if(el.tagName==="IMG") {
      el.onload=()=>ready("Select to view at 1:1.");
      return;
    }
    el.addEventListener("loadedmetadata",()=>ready(Number.isFinite(el.duration)?el.duration.toFixed(2)+" seconds":"Duration unreported"));
    el.addEventListener("volumechange",()=>{
      if(!el.muted) for(const p of players()) if(p!==el) p.muted=true;
    });
    el.addEventListener("seeking",()=>{
      if(!host?.querySelector("#cp-linked")?.checked) return;
      for(const p of players()) if(p!==el && !p.seeking && Number.isFinite(p.duration) && Math.abs(p.currentTime-el.currentTime)>.08){
        if(el.currentTime>p.duration){pause();status("Outside shared playback range.");return;}
        p.currentTime=el.currentTime;
      }
    });
    for(const event of ["waiting","ended","pause"]) el.addEventListener(event,()=>{
      if(host?.querySelector("#cp-linked")?.checked) {
        pause();
        status(event==="waiting"?"Buffering · resume when both sources are ready":"Paused");
      }
    });
    el.addEventListener("timeupdate",()=>{
      const [first,second]=players();
      if(el!==first || !second || first.paused || second.paused || !host?.querySelector("#cp-linked")?.checked) return;
      if(Math.abs(first.currentTime-second.currentTime)>.12) second.currentTime=first.currentTime;
    });
  }

  async function mount(target,snapshot,id,compare,autoPlay=false) {
    release();
    const ticket=generation;
    host=target;
    media=mediaItems(snapshot).filter(playable);
    const a=media.find(x=>x.artifact_id===id) || media[0];
    const b=media.find(x=>x.artifact_id===compare&&x!==a);
    selected=[a,b].filter(Boolean);
    if(!a) {
      host.innerHTML='<p class="cp-panel">No playable media in this snapshot. Waiting for a linked artifact.</p>';
      return {status:"No media available"};
    }
    const options=which=>media.filter(x=>which===0||a!==x).map(x=>
      `<option value="${esc(x.artifact_id)}" ${selected[which]===x?"selected":""}>${text(x.display_name)}</option>`).join("");
    host.innerHTML=`<section aria-label="Media review theater">
      <div class="cp-row cp-pickers"><label>Source A<select data-player="a">${options(0)}</select></label>
        <label>Compare B<select data-player="b"><option value="">Single source</option>${options(1)}</select></label>
        ${btn("renew","Reload media")}</div>
      <div class="cp-row">${selected.some(x=>!x.media_type.startsWith("image/"))?btn("play","Play")+btn("pause-media","Pause"):""}
        ${b?'<label><input id="cp-linked" type="checkbox" checked> Link seeks</label>':""}
        <span data-transport role="status">${b?"Shared seconds · B starts muted":"Use the player to scrub."}</span></div>
      <div class="cp-players">${selected.map(column).join("")}</div></section>`;
    for (const [i,file] of selected.entries()) {
      const node=host.querySelector(`[data-column="${i}"]`);
      try {
        const url=await selector(file);
        if(ticket!==generation) return {status:"Selection changed"};
        const player=node.querySelector("img,audio,video");
        bindPlayer(node,player,file);
        player.src=url;
      } catch(e) {
        if(ticket===generation) node.querySelector("[data-play-state]").textContent=e.message;
        if(i===0) throw e;
      }
    }
    if(autoPlay) await play();
    return {status:autoPlay?"Playback started":"Media selected", selected:a.artifact_id};
  }
  async function rate(button) {
    const file=selected.find(a=>a.artifact_id===button.dataset.id);
    if(!file) throw Error("Select media again.");
    pause();
    await propose("cockpit.rate_media",{artifact_id:file.artifact_id,evidence_sha256:file.sha256,
      verdict:button.dataset.verdict,note:button.closest("article").querySelector("[data-draft]").value});
  }
  function zoom(index) {
    const img=host.querySelector(`[data-column="${Number(index)}"] img`);
    if(!img?.naturalWidth) return;
    const dlg=document.createElement("dialog");
    dlg.className="cp-dialog cp-zoom";
    dlg.setAttribute("aria-label",img.alt);
    dlg.innerHTML='<button class="cp-button" type="button" autofocus>Close original size</button>';
    dlg.querySelector("button").onclick=()=>dlg.close();
    dlg.append(img.cloneNode());
    const trigger=document.activeElement;
    dlg.onclose=()=>{dlg.remove();trigger?.focus();};
    document.body.append(dlg);
    dlg.showModal();
  }
  return {mount,release,play,pause,rate,zoom,contactSheet,selection:()=>selected.map(a=>a.artifact_id)};
}

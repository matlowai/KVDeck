/** Puts a character where the voice orb is, and feeds it what is happening. The orb stays if a character cannot load. */
export const AVATARS = [
  { id: "penguin", label: "Penguin", load: async () => (await import("./avatar_penguin.js")).mountPenguin },
  { id: "archmage", label: "Archmage", load: async () => (await import("./avatar_pixel.js")).mountPixelPenguin },
  { id: "orb", label: "Orb", load: null },
];
const KEY = "kvdeck.voiceAvatar";
const OUTFITS = ["scarf", "crown", "explorer", "none"];
const read = (k, d) => { try { return localStorage.getItem(k) || d; } catch { return d; } };
const write = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private window */ } };

/** What the character should be doing. The sound actually coming out wins over what the page thinks. */
export function avatarState(orbClass, speakerActive) {
  if (speakerActive) return "speaking";
  const s = /state-([a-z]+)/.exec(orbClass || "")?.[1] || "check";
  if (s === "speaking") return "listening";
  return ["check", "listening", "thinking", "muted"].includes(s) ? s : s === "recording" || s === "ptt" ? "listening" : "check";
}

export function createAvatarHost({ orb, bar, getVoice, rack = null }) {
  let face = null, raf = 0, token = 0, current = "", box = null;
  const tick = () => {
    if (!face) return;
    const v = getVoice?.() || {};
    face.setState(avatarState(orb.className, v.active)); face.setLevel(v.active ? v.level || 0 : 0);
    face.setMic(parseFloat(orb.style.getPropertyValue("--orb-level")) || 0);
    raf = requestAnimationFrame(tick);
  };
  const stop = () => { cancelAnimationFrame(raf); token += 1; face?.destroy(); face = null; box?.remove(); box = null; orb.removeAttribute("data-avatar"); };
  async function show(id = read(KEY, "penguin")) {
    const a = AVATARS.find((x) => x.id === id) || AVATARS[0]; stop(); current = a.id; const mine = token; rack?.setBird(a.id); paintBar();
    if (!a.load) return;
    try {
      const mount = await a.load(); if (mine !== token) return;
      box = document.createElement("div"); box.className = "avatar-box"; orb.appendChild(box); orb.dataset.avatar = a.id;
      face = mount(box); face.setOutfit?.(read(KEY + ".outfit", "scarf")); tick();
    } catch (err) { stop(); current = "orb"; paintBar(); console.warn("Voice character could not load; keeping the orb.", err); }
  }
  function button(label, on, click, title) { const b = document.createElement("button"); b.type = "button"; b.className = "avatar-chip"; b.textContent = label; b.setAttribute("aria-pressed", String(on)); if (title) b.title = title; b.addEventListener("click", click); return b; }
  function paintBar() {
    if (!bar) return;
    bar.replaceChildren(...AVATARS.map((a) => button(a.label, a.id === current, () => { write(KEY, a.id); show(a.id); })));
    if (current === "penguin") bar.append(button("Change outfit", false, () => { const n = OUTFITS[(OUTFITS.indexOf(read(KEY + ".outfit", "scarf")) + 1) % OUTFITS.length]; write(KEY + ".outfit", n); face?.setOutfit?.(n); face?.play?.("hop"); }, "Scarf, crown, goggles or none"));
    if (rack) bar.append(button("Voice character", rack.isOpen(), () => { rack.toggle(); paintBar(); }, "Sliders for how he sounds"));
  }
  return { show, stop, current: () => current, play: (trick) => face?.play?.(trick) };
}

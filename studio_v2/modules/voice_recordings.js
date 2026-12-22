/**
 * KVDeck Studio v2: spoken turns in the chat.
 *
 * A spoken turn shows what he heard (written down by the brain from the same sound, so it can be wrong) and an
 * Examine panel over the recording the server still holds. Recordings are asked for over a second socket,
 * because the voice socket closes when you leave voice mode.
 */
import { escapeHtml } from "./utils.js";

export const PENDING_TEXT = "Spoken message…";

const MIC_SVG = `<svg class="voice-mic" width="13" height="13" viewBox="0 0 24 24" role="img" aria-label="Spoken" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>`;

export function failedLabel(seconds) {
  const s = Number(seconds);
  return Number.isFinite(s) && s > 0 ? `Spoken, ${s.toFixed(1)} s (could not write it down)` : "Spoken (could not write it down)";
}

/** The user's side of a spoken turn. `recording` comes with turn_complete when the server kept the sound. */
export function makeVoiceTurn(msg) {
  const kept = msg?.recording;
  return {
    role: "user",
    content: kept ? PENDING_TEXT : "Spoken message",
    localOnly: true,
    voice: {
      sessionId: String(msg?.session_id || ""),
      turnId: msg?.turn_id ?? null,
      key: kept ? String(kept.key || "") : "",
      seconds: Number(kept?.seconds) || 0,
      status: kept ? "pending" : "none",
    },
  };
}

export function settleHeard(turn, ok, text) {
  const heard = ok ? String(text || "").trim() : "";
  turn.content = heard || failedLabel(turn.voice.seconds);
  turn.voice.status = heard ? "heard" : "failed";
}

export function renderVoiceBubbleHtml(turn, idx) {
  const v = turn.voice;
  const caption = v.status === "heard" ? `<span class="voice-caption">What he heard</span>` : "";
  const button = v.key
    ? `<button type="button" class="voice-examine-btn" data-voice-examine="${Number(idx)}">Examine</button>`
    : "";
  return `<div class="msg-user-bubble is-voice is-${escapeHtml(v.status)}">${MIC_SVG}<span class="voice-body">${caption}<span class="voice-text">${escapeHtml(turn.content)}</span></span>${button}</div>`;
}

/** Nearest tokens of the slots the brain was given, joined in order. A rough look only. */
export function joinNearestTokens(slots) {
  return (slots || [])
    .filter((s) => s.heard && s.slot_type === "speech" && s.neighbors?.length)
    .map((s) => String(s.neighbors[0].token ?? ""))
    .join("")
    .trim();
}

function slotName(slot) {
  if (slot.slot_type === "speech") return "speech";
  if (slot.slot_type === "pause") return "pause";
  if (slot.slot_type === "ast_context") return `sound ${slot.label}`;
  return slot.label || slot.slot_type;
}

export function renderSlotTableHtml(slots) {
  const rows = (slots || []).map((s) => {
    const near = (s.neighbors || [])
      .map((n) => {
        const cos = typeof n.cosine === "number" ? n.cosine.toFixed(2) : "?";
        return `<span class="voice-near"><code>${escapeHtml(JSON.stringify(String(n.token ?? "")).slice(1, -1))}</code> ${escapeHtml(cos)}</span>`;
      })
      .join("");
    return `<tr class="${s.heard ? "" : "is-left-out"}"><td>${escapeHtml(s.idx)}</td><td>${s.time_s == null ? "" : escapeHtml(`${s.time_s.toFixed(2)} s`)}</td><td>${escapeHtml(slotName(s))}${s.heard ? "" : " (not given to him)"}</td><td>${s.loudness_dbfs == null ? "" : escapeHtml(`${s.loudness_dbfs.toFixed(1)} dBFS`)}</td><td>${near}</td></tr>`;
  });
  return `<table class="voice-slots"><thead><tr><th>#</th><th>About when</th><th>Slot</th><th>Loudness</th><th>Nearest tokens, similarity</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
}

export function renderFactsHtml(report) {
  const f = report.facts || {};
  const rows = [
    ["Tokens he was given", f.num_tokens],
    ["Tokens from the ear", f.ear_tokens],
    ["Vector size", f.hidden_size && `${f.hidden_size} (${f.dtype})`],
    ["Raw size", f.bytes && `${(f.bytes / 1024).toFixed(0)} KB`],
    ["Recording", f.seconds && `${f.seconds} s`],
    ["Rate", f.speech_slots_per_s && `${f.speech_slots_per_s} speech slots a second`],
    ["Short hash", f.hash],
    ["Slot look-up", report.xray_ms != null && `${report.xray_ms} ms`],
    ["Second pass of the ear", report.same_as_heard ? "same vectors as he heard" : "differs from what he heard"],
  ];
  return `<dl class="voice-facts">${rows
    .filter(([, v]) => v !== undefined && v !== null && v !== false && v !== "")
    .map(([k, v]) => `<div><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`)
    .join("")}</dl>`;
}

/**
 * `connect` opens a Direct Neural Audio socket ({onJson, onStatus} to a WebSocket). `render` redraws the chat.
 * `voiceSocket` returns the live voice socket, which is where "what he heard" arrives.
 */
export function createVoiceRecordings({ connect, render, voiceSocket }) {
  const listening = new WeakMap(); // voice socket -> turns still waiting
  let dialog = null;

  /** One request on its own socket. Resolves with the reply of that type. */
  function ask(turn, message, replyType, handle) {
    const v = turn.voice;
    const frame = { session_id: v.sessionId, key: v.key, turn_id: v.turnId, ...message };
    const conn = handle || openChannel();
    return conn.send(frame, replyType).finally(() => {
      if (!handle) conn.close();
    });
  }

  function openChannel() {
    const waiting = new Map();
    const queue = [];
    let socket = null;
    let ready = false;
    let requestId = 0;
    const failAll = (why) => {
      for (const w of waiting.values()) w.reject(new Error(why));
      waiting.clear();
      queue.length = 0;
    };
    socket = connect({
      onJson(msg) {
        if (msg?.type === "session_ready") {
          ready = true;
          while (queue.length) socket.send(queue.shift());
          return;
        }
        const w = waiting.get(msg?.request_id);
        if (!w || msg.type !== w.type) return;
        waiting.delete(msg.request_id);
        if (msg.ok) w.resolve(msg);
        else w.reject(new Error(msg.error || "No answer"));
      },
      onStatus(st) {
        if (st === "closed" || st === "error") failAll("The connection to the voice server closed.");
      },
    });
    return {
      send(frame, type) {
        requestId += 1;
        const id = `r${requestId}`;
        const text = JSON.stringify({ ...frame, request_id: id });
        return new Promise((resolve, reject) => {
          if (socket.readyState > 1) return reject(new Error("The connection to the voice server closed."));
          waiting.set(id, { resolve, reject, type });
          if (ready && socket.readyState === 1) socket.send(text);
          else queue.push(text);
        });
      },
      close() {
        failAll("Closed");
        socket.close();
      },
    };
  }

  /** Call when the turn is added to the chat: waits for the words, and asks again if the voice socket goes first. */
  function follow(turn) {
    if (turn.voice.status !== "pending") return;
    const socket = voiceSocket();
    const finish = (ok, text) => {
      if (turn.voice.status !== "pending") return;
      settleHeard(turn, ok, text);
      render();
    };
    const askAgain = () =>
      ask(turn, { type: "decode", mode: "verbatim" }, "decode_result").then(
        (r) => finish(true, r.text),
        () => finish(false),
      );
    if (!socket || socket.readyState !== 1) {
      askAgain();
      return;
    }
    let turns = listening.get(socket);
    if (!turns) {
      turns = new Map();
      listening.set(socket, turns);
      socket.addEventListener("message", (ev) => {
        if (typeof ev.data !== "string" || !ev.data.includes('"heard_text"')) return;
        let msg;
        try {
          msg = JSON.parse(ev.data);
        } catch {
          return;
        }
        if (msg.type !== "heard_text") return;
        const waiting = turns.get(`${msg.session_id}:${msg.turn_id}`);
        turns.delete(`${msg.session_id}:${msg.turn_id}`);
        waiting?.finish(msg.ok, msg.text);
      });
      socket.addEventListener("close", () => {
        for (const waiting of turns.values()) waiting.askAgain();
        turns.clear();
      });
    }
    turns.set(`${turn.voice.sessionId}:${turn.voice.turnId}`, { finish, askAgain });
  }

  function download(name, b64) {
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([bytes], { type: "application/octet-stream" }));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function open(turn) {
    dialog?.close();
    const channel = openChannel();
    const el = document.createElement("dialog");
    dialog = el;
    el.className = "voice-examine";
    el.setAttribute("aria-labelledby", "voice-examine-title");
    el.innerHTML = `
      <header><h2 id="voice-examine-title">Examine this recording</h2><button type="button" data-ve="close">Close</button></header>
      <section><h3>What he heard</h3><p class="voice-heard"></p><p class="voice-note">Written down by the brain from the sound. It can be wrong.</p></section>
      <section><h3>Ways to decode</h3>
        <div class="voice-ways">
          <button type="button" data-ve="nearest" disabled>Nearest tokens joined</button>
          <button type="button" data-ve="verbatim">Write down what was said</button>
          <button type="button" data-ve="describe">Describe the sound</button>
        </div>
        <form class="voice-ask"><input type="text" name="q" maxlength="2000" aria-label="A question about the recording" placeholder="Ask about the recording" /><button type="submit">Ask</button></form>
        <ol class="voice-answers" aria-live="polite"></ol>
        <p class="voice-note">Nearest tokens are only a rough look: he reads the vectors, not these words.</p>
      </section>
      <section><h3>The neural tokens</h3><div class="voice-report" aria-live="polite">Looking…</div>
        <button type="button" data-ve="raw">Download raw</button></section>`;
    const $ = (sel) => el.querySelector(sel);
    $(".voice-heard").textContent = turn.content;
    let slots = [];

    const answer = (title) => {
      const li = document.createElement("li");
      li.innerHTML = `<strong></strong><p>Asking…</p>`;
      li.querySelector("strong").textContent = title;
      $(".voice-answers").prepend(li);
      return (text) => (li.querySelector("p").textContent = text);
    };
    const decode = (mode, title, question) => {
      const show = answer(title);
      return ask(turn, { type: "decode", mode, question }, "decode_result", channel).then(
        (r) => {
          show(`${r.text}  (${r.ms} ms)`);
          if (mode === "verbatim") {
            settleHeard(turn, true, r.text);
            $(".voice-heard").textContent = turn.content;
            render();
          }
        },
        (err) => show(err.message),
      );
    };

    el.addEventListener("click", (ev) => {
      const what = ev.target.closest("[data-ve]")?.dataset.ve;
      if (what === "close") el.close();
      else if (what === "nearest") answer("Nearest tokens joined")(joinNearestTokens(slots) || "No speech slots.");
      else if (what === "verbatim") decode("verbatim", "What was said");
      else if (what === "describe") decode("describe", "The sound");
      else if (what === "raw") {
        ask(turn, { type: "examine_raw" }, "examine_raw", channel).then(
          (r) => download(`turn${turn.voice.turnId}_${r.num_tokens}x${r.hidden_size}.bf16`, r.data_b64),
          (err) => answer("Download raw")(err.message),
        );
      }
    });
    $(".voice-ask").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const input = $(".voice-ask input");
      const question = input.value.trim();
      if (!question) return;
      input.value = "";
      decode("ask", question, question);
    });
    el.addEventListener("close", () => {
      channel.close();
      el.remove();
      if (dialog === el) dialog = null;
    });
    document.body.appendChild(el);
    el.showModal();

    ask(turn, { type: "examine" }, "examine_report", channel).then(
      (r) => {
        slots = r.slots || [];
        const words = r.vocab_loaded && joinNearestTokens(slots);
        $('[data-ve="nearest"]').disabled = !words;
        const missing = r.vocab_loaded
          ? ""
          : `<p class="voice-note">The ear has no word table loaded, so it cannot name the nearest tokens.</p>`;
        $(".voice-report").innerHTML = renderFactsHtml(r) + missing + renderSlotTableHtml(slots);
      },
      (err) => ($(".voice-report").textContent = err.message),
    );
  }

  return { follow, open };
}

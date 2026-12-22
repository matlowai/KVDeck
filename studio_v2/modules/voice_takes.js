// Records what the page really played for each reply, with the timing of every piece.

function toBase64Pcm16(blocks, total) {
  const pcm = new Int16Array(total);
  let i = 0;
  for (const b of blocks) for (const v of b) pcm[i++] = Math.max(-1, Math.min(1, v)) * 32767;
  const bytes = new Uint8Array(pcm.buffer);
  let s = "";
  for (let k = 0; k < bytes.length; k += 32768) s += String.fromCharCode(...bytes.subarray(k, k + 32768));
  return btoa(s);
}

export function createTakeRecorder({ send }) {
  let ctx = null;
  let take = null;
  let clock = null; // smallest (page time - audio time) seen: anything above it is the page being late
  let finishTimer = null;

  async function attach(audioCtx, node) {
    if (ctx || !audioCtx.audioWorklet) return;
    ctx = audioCtx;
    await ctx.audioWorklet.addModule("/v2/modules/voice_tap_worklet.js");
    const tap = new AudioWorkletNode(ctx, "voice-tap", { numberOfInputs: 1, numberOfOutputs: 0 });
    node.connect(tap);
    tap.port.onmessage = ({ data }) => {
      const offset = performance.now() - data.at * 1000;
      clock = clock === null ? offset : Math.min(clock, offset);
      if (!take) return;
      const late = Math.round(offset - clock);
      if (late > 60) take.late.push([Math.round((data.at - take.startedAt) * 1000), late]);
      if (take.nextAt !== null && data.at - take.nextAt > 0.002) take.lost += 1;
      take.nextAt = data.at + data.samples.length / ctx.sampleRate;
      if (take.firstBlock === null) take.firstBlock = data.at;
      take.blocks.push(data.samples);
    };
  }

  function piece({ sessionId, epoch, startAt, seconds, ranDry }) {
    if (!ctx) return;
    clearTimeout(finishTimer);
    if (take && (take.sessionId !== sessionId || take.epoch !== epoch)) finish("next reply");
    take ||= {
      sessionId, epoch, startedAt: ctx.currentTime, arrivedAt: performance.now(),
      pieces: [], blocks: [], late: [], lost: 0, nextAt: null, firstBlock: null,
    };
    take.pieces.push({
      arrived_ms: Math.round(performance.now() - take.arrivedAt),
      plays_at_ms: Math.round((startAt - take.startedAt) * 1000),
      ms: Math.round(seconds * 1000),
      ran_dry: Boolean(ranDry),
    });
  }

  // Playback ran out. Wait before closing the take: a late piece may still come, and that gap is what we look for.
  function idle() {
    clearTimeout(finishTimer);
    finishTimer = setTimeout(() => finish("played to the end"), 4000);
  }

  function finish(ended) {
    clearTimeout(finishTimer);
    const t = take;
    take = null;
    if (!t || !t.blocks.length) return;
    const total = t.blocks.reduce((n, b) => n + b.length, 0);
    Promise.resolve(send({
      session_id: t.sessionId, epoch: t.epoch, rate: ctx.sampleRate,
      first_block_s: t.firstBlock - t.startedAt, pieces: t.pieces, ended, late_ms: t.late, lost_blocks: t.lost,
      browser: navigator.userAgent, pcm16_b64: toBase64Pcm16(t.blocks, total),
    })).catch((e) => console.warn("voice take not saved", e));
  }

  return { attach, piece, idle, finish };
}

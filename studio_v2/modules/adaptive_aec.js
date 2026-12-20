/**
 * KVDeck Studio v2 — Adaptive Reference Delay Estimator, NLMS Echo Canceller & Double-Talk Detector
 * Pure ES module (zero external dependencies, <= 380 LOC).
 * Discovers speaker-to-mic delay across 5–420 ms via reference-locked NCC + PSR, cancels speaker
 * echo with NLMS adaptive FIR filtering, and freezes adaptation on uncorrelated double-talk.
 */

export const AEC_SAMPLE_RATE = 16000;
export const AEC_MIN_DELAY_MS = 5;
export const AEC_MAX_DELAY_MS = 420;
export const AEC_MIN_NCC = 0.35;
export const AEC_MIN_PSR = 3.0;
export const AEC_CONFIRM_TOLERANCE_MS = 6;
export const AEC_CONFIRM_FRAMES = 2;

const RING_SIZE = 32768; // 2.048 s @ 16 kHz
const RING_MASK = RING_SIZE - 1;
const COARSE_DECIM = 4; // 4 kHz coarse search rate (0.25 ms/sample)
const COARSE_SIZE = RING_SIZE / COARSE_DECIM; // 8192
const COARSE_MASK = COARSE_SIZE - 1;
const FIFO_SIZE = 65536; // 4.096 s far-end playback FIFO @ 16 kHz
const FIFO_MASK = FIFO_SIZE - 1;
const PRE_EMPH = 0.85;

export function resampleTo16kFloat32(samples, inputSampleRate = 24000, targetSampleRate = AEC_SAMPLE_RATE) {
  if (!samples || !samples.length) return new Float32Array(0);
  const inRate = Math.max(1, Number(inputSampleRate) || targetSampleRate);
  const outRate = Math.max(1, Number(targetSampleRate) || AEC_SAMPLE_RATE);
  if (inRate === outRate) return Float32Array.from(samples);
  const ratio = inRate / outRate;
  const nIn = samples.length;
  const outLen = Math.max(1, Math.floor(nIn / ratio));
  const out = new Float32Array(outLen);
  const ds = ratio > 1.05;
  for (let i = 0; i < outLen; i += 1) {
    const pos = i * ratio;
    const i0 = Math.min(nIn - 1, Math.floor(pos));
    const i1 = Math.min(nIn - 1, i0 + 1);
    const frac = pos - i0;
    if (ds) {
      const s0 = 0.25 * samples[i0 > 0 ? i0 - 1 : 0] + 0.5 * samples[i0] + 0.25 * samples[i0 < nIn - 1 ? i0 + 1 : nIn - 1];
      const s1 = 0.25 * samples[i1 > 0 ? i1 - 1 : 0] + 0.5 * samples[i1] + 0.25 * samples[i1 < nIn - 1 ? i1 + 1 : nIn - 1];
      out[i] = s0 * (1 - frac) + s1 * frac;
    } else {
      out[i] = samples[i0] * (1 - frac) + samples[i1] * frac;
    }
  }
  return out;
}

export function formatAecStatusBadge(telemetry, { greetingMode = "static" } = {}) {
  const t = telemetry || {};
  if (t.locked) {
    const ms = Math.round(Number(t.delayMs) || 0);
    const erle = Number.isFinite(Number(t.erleDb)) ? Number(t.erleDb).toFixed(1) : "0.0";
    return `AEC Locked · ${ms} ms · ${erle} dB ERLE`;
  }
  if (t.calibrating || (greetingMode && greetingMode !== "off" && t.farEndActive)) {
    return "Calibrating on greeting…";
  }
  return t.farEndActive ? "AEC Searching (5–420 ms)…" : "AEC Standby · 5–420 ms";
}

export function createAdaptiveAec({
  sampleRate = AEC_SAMPLE_RATE,
  minDelayMs = AEC_MIN_DELAY_MS,
  maxDelayMs = AEC_MAX_DELAY_MS,
  minNcc = AEC_MIN_NCC,
  minPsr = AEC_MIN_PSR,
  confirmToleranceMs = AEC_CONFIRM_TOLERANCE_MS,
  confirmFrames = AEC_CONFIRM_FRAMES,
  filterTaps = 256,
  prePadSamples = 32,
  nlmsMu = 0.45,
  nlmsEps = 1e-3,
  nearEndRmsThreshold = 0.018,
  dtdCorrThreshold = 0.34,
  dtdHangoverFrames = 4,
} = {}) {
  const sr = Math.max(8000, Math.trunc(sampleRate));
  const minDelaySamples = Math.max(1, Math.round((minDelayMs * sr) / 1000));
  const maxDelaySamples = Math.min(RING_SIZE - filterTaps - 1600, Math.round((maxDelayMs * sr) / 1000));
  const tolSamples = Math.max(1, Math.round((confirmToleranceMs * sr) / 1000));
  const L = Math.max(32, Math.trunc(filterTaps));
  const prePad = Math.max(0, Math.min(L - 16, Math.trunc(prePadSamples)));

  const farFifo = new Float32Array(FIFO_SIZE), xRing = new Float32Array(RING_SIZE), yRing = new Float32Array(RING_SIZE);
  const xCoarse = new Float32Array(COARSE_SIZE), yCoarse = new Float32Array(COARSE_SIZE), h = new Float32Array(L);

  const coarseWin = 240; // 60 ms @ 4 kHz
  const minCoarseLag = Math.max(1, Math.floor(minDelaySamples / COARSE_DECIM));
  const maxCoarseLag = Math.min(COARSE_SIZE - coarseWin - 4, Math.ceil(maxDelaySamples / COARSE_DECIM));
  const coarseCorrBuf = new Float32Array(maxCoarseLag + 1);
  const yCoarseSnap = new Float32Array(coarseWin);
  const mainLobeExclude = Math.round((10 * (sr / COARSE_DECIM)) / 1000); // +-10 ms

  let fifoRead = 0, fifoWrite = 0, fifoCount = 0;
  let sampleClock = 0, coarseClock = 0, decimAccX = 0, decimAccY = 0, decimPos = 0, prevX = 0, prevY = 0;
  let locked = false, delaySamples = 0, delayMs = 0, nccPeak = 0, psr = 0;
  let candidateDelay = -1, candidateHits = 0, frameCount = 0;
  let farEndActive = false, farTailFrames = 0, greetingActive = false, calibratedByGreeting = false;
  let emaEy = 0, emaEe = 0, erleDb = 0, doubleTalk = false, freezeFrames = 0, adaptFrames = 0;
  let lastCorrYX = 0, lastCorrEX = 0;

  function pushFarEnd(samples, inputSampleRate = 24000) {
    if (!samples || !samples.length) return 0;
    const resampled = resampleTo16kFloat32(samples, inputSampleRate, sr);
    for (let i = 0; i < resampled.length; i += 1) {
      if (fifoCount >= FIFO_SIZE) {
        fifoRead = (fifoRead + 1) & FIFO_MASK;
        fifoCount -= 1;
      }
      farFifo[fifoWrite] = resampled[i];
      fifoWrite = (fifoWrite + 1) & FIFO_MASK;
      fifoCount += 1;
    }
    return resampled.length;
  }

  function flushFarEnd() { fifoRead = 0; fifoWrite = 0; fifoCount = 0; }
  function setCalibrationGreetingActive(active) { greetingActive = Boolean(active); }

  function estimateEchoDelay() {
    const empty = { valid: false, delaySamples: 0, delayMs: 0, nccPeak: 0, psr: 0 };
    const effMaxLag = Math.min(maxCoarseLag, coarseClock - coarseWin - 2);
    if (effMaxLag < minCoarseLag + 64) return empty;

    let meanY = 0;
    for (let j = 0; j < coarseWin; j += 1) {
      const v = yCoarse[(coarseClock - coarseWin + j) & COARSE_MASK];
      yCoarseSnap[j] = v;
      meanY += v;
    }
    meanY /= coarseWin;
    let ey = 0;
    for (let j = 0; j < coarseWin; j += 1) {
      const v = yCoarseSnap[j] - meanY;
      yCoarseSnap[j] = v;
      ey += v * v;
    }
    if (ey < 1e-4) return empty;

    // Stage 1: Coarse 4 kHz pre-emphasized NCC over causal window [5 ms, 420 ms]
    let bestCoarseLag = -1, bestCoarseR = 0, validLags = 0;
    for (let lag = minCoarseLag; lag <= effMaxLag; lag += 1) {
      let dot = 0, ex = 0;
      const base = coarseClock - coarseWin - lag;
      for (let j = 0; j < coarseWin; j += 1) {
        const xv = xCoarse[(base + j) & COARSE_MASK];
        dot += yCoarseSnap[j] * xv;
        ex += xv * xv;
      }
      if (ex < 1e-4) { coarseCorrBuf[lag] = 0; continue; }
      const r = Math.abs(dot) / Math.sqrt(ex * ey + 1e-12);
      coarseCorrBuf[lag] = r;
      validLags += 1;
      if (r > bestCoarseR) { bestCoarseR = r; bestCoarseLag = lag; }
    }
    if (bestCoarseLag < 0 || validLags < 32 || bestCoarseR < minNcc * 0.7) {
      return { valid: false, delaySamples: 0, delayMs: 0, nccPeak: bestCoarseR, psr: 0 };
    }

    // Peak-to-Sidelobe Ratio (PSR) excluding +-10 ms main lobe
    let sideSum = 0, sideSq = 0, sideCount = 0, maxSide = 0;
    for (let lag = minCoarseLag; lag <= effMaxLag; lag += 1) {
      if (Math.abs(lag - bestCoarseLag) <= mainLobeExclude) continue;
      const r = coarseCorrBuf[lag];
      sideSum += r; sideSq += r * r; sideCount += 1;
      if (r > maxSide) maxSide = r;
    }
    const sideMean = sideCount > 0 ? sideSum / sideCount : 0;
    const sideStd = Math.sqrt(sideCount > 0 ? Math.max(0, sideSq / sideCount - sideMean * sideMean) : 0);
    const coarsePsr = (bestCoarseR - sideMean) / (sideStd + 1e-6);

    // Stage 2: Fine full-rate 16 kHz NCC (+-8 samples around coarse peak)
    const center = bestCoarseLag * COARSE_DECIM;
    const fineLo = Math.max(minDelaySamples, center - 8);
    const fineHi = Math.min(maxDelaySamples, center + 8);
    const fineWin = Math.min(1280, sampleClock - fineHi - 2);
    if (fineWin < 256) return empty;
    let eyFull = 0;
    for (let j = 0; j < fineWin; j += 1) {
      const yv = yRing[(sampleClock - fineWin + j) & RING_MASK];
      eyFull += yv * yv;
    }
    let bestFineDelay = center, bestFineR = 0;
    for (let d = fineLo; d <= fineHi; d += 1) {
      let dot = 0, ex = 0;
      const base = sampleClock - fineWin - d;
      for (let j = 0; j < fineWin; j += 1) {
        const xv = xRing[(base + j) & RING_MASK];
        dot += yRing[(sampleClock - fineWin + j) & RING_MASK] * xv;
        ex += xv * xv;
      }
      const r = ex > 1e-5 && eyFull > 1e-5 ? Math.abs(dot) / Math.sqrt(ex * eyFull + 1e-12) : 0;
      if (r > bestFineR) { bestFineR = r; bestFineDelay = d; }
    }

    const estMs = (bestFineDelay / sr) * 1000;
    const valid =
      bestFineR >= minNcc && coarsePsr >= minPsr && bestCoarseR >= 1.35 * maxSide &&
      estMs >= minDelayMs && estMs <= maxDelayMs;
    return { valid, delaySamples: bestFineDelay, delayMs: estMs, nccPeak: bestFineR, psr: coarsePsr };
  }

  function processMicFrame(micFloat32) {
    const N = micFloat32 ? micFloat32.length : 0;
    const residual = new Float32Array(N);
    if (!N) {
      return { residual, doubleTalk: false, farEndActive: false, locked, delayMs, nccPeak, psr, erleDb, calibratedByGreeting, corrYX: 0, corrEX: 0, weightsFrozen: false };
    }

    frameCount += 1;
    const frameStartClock = sampleClock;
    let frameFarEnergy = 0;

    // 1. Stamp playback-aligned far-end + mic frame into 16 kHz & 4 kHz coarse rings
    for (let i = 0; i < N; i += 1) {
      let xv = 0;
      if (fifoCount > 0) {
        xv = farFifo[fifoRead];
        fifoRead = (fifoRead + 1) & FIFO_MASK;
        fifoCount -= 1;
      }
      const yv = micFloat32[i];
      const idx = sampleClock & RING_MASK;
      xRing[idx] = xv; yRing[idx] = yv;
      decimAccX += xv - PRE_EMPH * prevX;
      decimAccY += yv - PRE_EMPH * prevY;
      prevX = xv; prevY = yv;
      frameFarEnergy += xv * xv;
      decimPos += 1;
      if (decimPos === COARSE_DECIM) {
        const cIdx = coarseClock & COARSE_MASK;
        xCoarse[cIdx] = decimAccX * 0.25;
        yCoarse[cIdx] = decimAccY * 0.25;
        coarseClock += 1; decimAccX = 0; decimAccY = 0; decimPos = 0;
      }
      sampleClock += 1;
    }

    if (Math.sqrt(frameFarEnergy / N) >= 0.006 || fifoCount > 0) {
      farTailFrames = Math.ceil(((maxDelayMs + 60) / 1000) * (sr / N));
    } else if (farTailFrames > 0) {
      farTailFrames -= 1;
    }
    farEndActive = farTailFrames > 0;

    // 2. Reference-locked delay estimator (strict >= 2-frame confirmation within +-6 ms)
    if (farEndActive && ((!locked && frameCount % 2 === 0) || (locked && frameCount % 10 === 0))) {
      const est = estimateEchoDelay();
      if (est.valid) {
        nccPeak = est.nccPeak; psr = est.psr;
        if (candidateHits === 0 || Math.abs(est.delaySamples - candidateDelay) > tolSamples) {
          candidateDelay = est.delaySamples; candidateHits = 1;
        } else {
          candidateHits += 1;
          candidateDelay = Math.round((candidateDelay + est.delaySamples) * 0.5);
          if (candidateHits >= confirmFrames) {
            if (!locked || Math.abs(candidateDelay - delaySamples) > prePad) {
              h.fill(0); emaEy = 0; emaEe = 0; erleDb = 0; adaptFrames = 0;
            }
            locked = true; delaySamples = candidateDelay; delayMs = (delaySamples / sr) * 1000;
            if (greetingActive) calibratedByGreeting = true;
          }
        }
      } else if (!locked) {
        nccPeak = est.nccPeak; psr = est.psr; candidateHits = 0;
      }
    }

    // 3. Pass through cleanly when unlocked or far-end silent
    if (!locked || !farEndActive) {
      residual.set(micFloat32);
      doubleTalk = false; lastCorrYX = 0; lastCorrEX = 0;
      return { residual, doubleTalk, farEndActive, locked, delayMs, nccPeak, psr, erleDb, calibratedByGreeting, corrYX: 0, corrEX: 0, weightsFrozen: false };
    }

    // 4. Frozen-weight filtering pass for Double-Talk Detection before NLMS adaptation
    const baseDelay = Math.max(0, delaySamples - prePad);
    let eY = 0, eX = 0, eYHat = 0, ePre = 0, dotYX = 0, dotEX = 0;
    for (let i = 0; i < N; i += 1) {
      const nIdx = frameStartClock + i;
      let yHat = 0;
      for (let k = 0; k < L; k += 1) yHat += h[k] * xRing[(nIdx - baseDelay - k) & RING_MASK];
      const yv = micFloat32[i];
      const xv = xRing[(nIdx - delaySamples) & RING_MASK];
      const err = yv - yHat;
      residual[i] = err;
      eY += yv * yv; eX += xv * xv; eYHat += yHat * yHat; ePre += err * err;
      dotYX += yv * xv; dotEX += err * xv;
    }
    const rmsY = Math.sqrt(eY / N), rmsX = Math.sqrt(eX / N);
    const rmsYHat = Math.sqrt(eYHat / N), rmsPre = Math.sqrt(ePre / N);
    const corrYX = eY > 1e-7 && eX > 1e-7 ? Math.abs(dotYX) / Math.sqrt(eY * eX + 1e-12) : 0;
    const corrEX = ePre > 1e-7 && eX > 1e-7 ? Math.abs(dotEX) / Math.sqrt(ePre * eX + 1e-12) : 0;
    lastCorrYX = corrYX; lastCorrEX = corrEX;

    const hasRefAtDelay = rmsX >= 0.006;
    const dtNow = Boolean(
      (rmsPre >= nearEndRmsThreshold && corrEX < dtdCorrThreshold && (adaptFrames >= 3 ? rmsPre > 0.22 * rmsYHat : corrYX < 0.45)) ||
      (!hasRefAtDelay && rmsY >= nearEndRmsThreshold && rmsPre >= nearEndRmsThreshold),
    );
    if (dtNow) freezeFrames = dtdHangoverFrames;
    else if (freezeFrames > 0) freezeFrames -= 1;
    doubleTalk = dtNow;
    const weightsFrozen = freezeFrames > 0;

    // 5. Sample-by-sample NLMS adaptation (ONLY when double-talk absent & reference active)
    if (!weightsFrozen && hasRefAtDelay) {
      let finalEe = 0;
      for (let i = 0; i < N; i += 1) {
        const nIdx = frameStartClock + i;
        let yHat = 0, normX = 0;
        for (let k = 0; k < L; k += 1) {
          const xk = xRing[(nIdx - baseDelay - k) & RING_MASK];
          yHat += h[k] * xk; normX += xk * xk;
        }
        const err = micFloat32[i] - yHat;
        residual[i] = err;
        finalEe += err * err;
        if (normX > 1e-4) {
          const step = (nlmsMu * err) / (normX + nlmsEps);
          for (let k = 0; k < L; k += 1) {
            const w = h[k] + step * xRing[(nIdx - baseDelay - k) & RING_MASK];
            h[k] = w > 4 ? 4 : w < -4 ? -4 : w;
          }
        }
      }
      adaptFrames += 1;
      if (rmsY >= 0.005) {
        const a = 0.25;
        emaEy = emaEy > 0 ? emaEy * (1 - a) + (eY / N) * a : eY / N;
        emaEe = emaEe > 0 ? emaEe * (1 - a) + (finalEe / N) * a : finalEe / N;
        erleDb = Math.max(0, Math.min(45, 10 * Math.log10((emaEy + 1e-9) / (emaEe + 1e-9))));
      }
    }
    return { residual, doubleTalk, farEndActive, locked, delayMs, nccPeak, psr, erleDb, calibratedByGreeting, corrYX, corrEX, weightsFrozen };
  }

  function getTelemetry() {
    return {
      locked, delayMs: Number(delayMs.toFixed(2)), delaySamples, nccPeak: Number(nccPeak.toFixed(3)),
      psr: Number(psr.toFixed(2)), erleDb: Number(erleDb.toFixed(2)), doubleTalk,
      calibratedByGreeting, calibrating: Boolean(greetingActive && !locked), farEndActive,
      corrYX: Number(lastCorrYX.toFixed(3)), corrEX: Number(lastCorrEX.toFixed(3)),
    };
  }

  function reset() {
    flushFarEnd();
    xRing.fill(0); yRing.fill(0); xCoarse.fill(0); yCoarse.fill(0); h.fill(0);
    sampleClock = 0; coarseClock = 0; decimAccX = 0; decimAccY = 0; decimPos = 0; prevX = 0; prevY = 0;
    locked = false; delaySamples = 0; delayMs = 0; nccPeak = 0; psr = 0;
    candidateDelay = -1; candidateHits = 0; frameCount = 0;
    farEndActive = false; farTailFrames = 0; greetingActive = false; calibratedByGreeting = false;
    emaEy = 0; emaEe = 0; erleDb = 0; doubleTalk = false; freezeFrames = 0; adaptFrames = 0;
    lastCorrYX = 0; lastCorrEX = 0;
  }

  return {
    pushFarEnd, flushFarEnd, setCalibrationGreetingActive, estimateEchoDelay,
    processMicFrame, getTelemetry, getWeights: () => Float32Array.from(h), reset,
  };
}

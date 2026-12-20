/**
 * KVDeck Studio v2 — Back-Compat API & Audio DSP Barrel
 *
 * Re-exports all symbols from `./modules/api_client.js` and `./modules/audio_dsp.js`
 * so existing callers and unit tests keep 100% backwards compatibility.
 */
export {
  DEFAULT_MAX_TOKENS,
  MIN_THINKING_MAX_TOKENS,
  api,
  buildHeaders,
  captureHumanToken,
  getHumanToken,
} from "./modules/api_client.js";

export {
  DBFS_FLOOR,
  DEFAULT_ECHO_TAIL_MS,
  SOFT_LIMIT_CEILING,
  connectDirectAudioWs,
  createEpochSafeAudioReceiver,
  createMicPcm16Streamer,
  evaluateEchoGuard,
  linearRmsToDbfs,
  resampleFloat32ToPcm16,
  softLimitSample,
} from "./modules/audio_dsp.js";

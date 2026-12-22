// Copies the page's own output, block by block, on the audio thread. Used only while recording takes.
class VoiceTap extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(2048);
    this.n = 0;
    this.at = 0;
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (this.n === 0) this.at = currentTime;
    if (ch) this.buf.set(ch, this.n);
    else this.buf.fill(0, this.n, this.n + 128);
    this.n += 128;
    if (this.n === this.buf.length) {
      this.port.postMessage({ at: this.at, samples: this.buf }, [this.buf.buffer]);
      this.buf = new Float32Array(2048);
      this.n = 0;
    }
    return true;
  }
}

registerProcessor("voice-tap", VoiceTap);

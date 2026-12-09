/**
 * AudioWorkletProcessor emitting 20 ms Int16 mono PCM frames (320 samples @ 16 kHz).
 * Replaces deprecated 4096-sample (256 ms) ScriptProcessorNode to cut capture + barge-in latency.
 */
class Pcm20msProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._frameSamples = 320; // 20 ms at 16 kHz
    this._buf = new Int16Array(this._frameSamples);
    this._offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const ch = input[0];
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      this._buf[this._offset++] = s < 0 ? Math.floor(s * 32768) : Math.floor(s * 32767);
      if (this._offset >= this._frameSamples) {
        const out = this._buf.slice(0);
        this.port.postMessage(out.buffer, [out.buffer]);
        this._offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm-20ms-processor", Pcm20msProcessor);

/**
 * Optional Acoustic Impact Assist (Web Audio API)
 * Listens for the characteristic crisp low-mid frequency sisal dart impact "thud"
 * (transient spike ~3.5x above rolling room noise floor in 80-600 Hz band).
 * Completely optional — the visual engine works 100% standalone without mic permission.
 */
export class AcousticImpactAssist {
  private ctx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private analyser: AnalyserNode | null = null;
  private rafId: number | null = null;
  private noiseFloor = 0.012;
  private lastTrigger = 0;
  private onImpact: () => void;

  constructor(onImpact: () => void) {
    this.onImpact = onImpact;
  }

  async start(): Promise<boolean> {
    if (!navigator.mediaDevices?.getUserMedia) return false;
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });

      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtx();
      const source = this.ctx.createMediaStreamSource(this.stream);

      // Band-pass around sisal thud frequencies (90..550 Hz)
      const filter = this.ctx.createBiquadFilter();
      filter.type = 'bandpass';
      filter.frequency.value = 240;
      filter.Q.value = 0.85;

      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 512;

      source.connect(filter);
      filter.connect(this.analyser);

      const buf = new Float32Array(this.analyser.fftSize);

      const loop = () => {
        if (!this.analyser) return;
        this.analyser.getFloatTimeDomainData(buf);
        let sumSq = 0;
        let peak = 0;
        for (let i = 0; i < buf.length; i++) {
          const v = Math.abs(buf[i]);
          sumSq += v * v;
          if (v > peak) peak = v;
        }
        const rms = Math.sqrt(sumSq / buf.length);
        const now = performance.now();

        // Detect sharp impulsive thud above adaptive room floor
        if (peak > Math.max(0.055, this.noiseFloor * 4.2) && rms > this.noiseFloor * 2.4) {
          if (now - this.lastTrigger > 450) {
            this.lastTrigger = now;
            this.onImpact();
          }
        } else {
          // Adapt background noise floor slowly
          this.noiseFloor = this.noiseFloor * 0.96 + rms * 0.04;
        }

        this.rafId = requestAnimationFrame(loop);
      };

      this.rafId = requestAnimationFrame(loop);
      return true;
    } catch {
      this.stop();
      return false;
    }
  }

  stop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.ctx) {
      this.ctx.close().catch(() => undefined);
      this.ctx = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.analyser = null;
  }
}

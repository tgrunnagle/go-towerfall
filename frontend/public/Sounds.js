import { Constants } from './Constants.js';

const MUTED_STORAGE_KEY = 'towerfall.muted';

// Each sound is made of layers that start together or after `at` seconds. A
// layer glides from one frequency to another while it fades out: a tone of the
// given wave, or noise through a filter at that frequency.
export const SOUNDS = {
    // A twang and a rush of air
    shot: [
        { wave: 'triangle', from: 520, to: 170, sec: 0.25, gain: 0.6 },
        { noise: 'bandpass', from: 3000, to: 700, sec: 0.3, gain: 0.6 },
    ],
    // Two rising bell notes
    fullCharge: [
        { wave: 'sine', from: 880, to: 880, sec: 0.2, gain: 0.5 },
        { wave: 'sine', from: 1320, to: 1320, sec: 0.4, gain: 0.5, at: 0.09 },
    ],
    // A soft, high click as the bow can shoot again after a cooldown
    ready: [
        { wave: 'sine', from: 1760, to: 1760, sec: 0.06, gain: 0.25 },
    ],
    // A soft rush of air as a catch window opens
    catchOpen: [
        { noise: 'bandpass', from: 1800, to: 3200, sec: 0.08, gain: 0.25 },
    ],
    // A dull, low tap as a window closes without a catch
    catchMiss: [
        { wave: 'triangle', from: 220, to: 140, sec: 0.1, gain: 0.3 },
    ],
    // A soft, lower click than the bow's as the player can catch again
    catchReady: [
        { wave: 'sine', from: 1320, to: 1320, sec: 0.05, gain: 0.2 },
    ],
    // A very soft, short blip as the player can dash again
    dashReady: [
        { wave: 'triangle', from: 900, to: 1100, sec: 0.04, gain: 0.12 },
    ],
    // A falling buzz
    break: [
        { wave: 'sawtooth', from: 300, to: 70, sec: 0.6, gain: 0.4 },
    ],
    // A short knock on stone
    landing: [
        { wave: 'sine', from: 190, to: 70, sec: 0.18, gain: 0.8 },
        { noise: 'lowpass', from: 1200, to: 300, sec: 0.08, gain: 0.5 },
    ],
    // Stone that breaks up and falls away: a crash and a low rumble
    crumble: [
        { noise: 'lowpass', from: 2400, to: 200, sec: 0.5, gain: 0.8 },
        { wave: 'triangle', from: 140, to: 50, sec: 0.4, gain: 0.5, at: 0.05 },
    ],
    // A short, rising boing
    bounce: [
        { wave: 'triangle', from: 260, to: 620, sec: 0.12, gain: 0.6 },
    ],
    // A spring that throws somebody up: a long, rising boing and a metal clank
    jumpPad: [
        { wave: 'triangle', from: 160, to: 720, sec: 0.3, gain: 0.6 },
        { wave: 'square', from: 1200, to: 600, sec: 0.06, gain: 0.2 },
    ],
    // Two quick, high blips
    pickup: [
        { wave: 'square', from: 660, to: 660, sec: 0.07, gain: 0.2 },
        { wave: 'square', from: 990, to: 990, sec: 0.14, gain: 0.2, at: 0.05 },
    ],
    // A bubble that bursts: a quick rising chirp and a hiss
    shieldPop: [
        { wave: 'sine', from: 400, to: 1500, sec: 0.12, gain: 0.7 },
        { noise: 'bandpass', from: 2600, to: 900, sec: 0.22, gain: 0.6, at: 0.06 },
    ],
    // A short, dry tick
    fuseTick: [
        { wave: 'square', from: 1500, to: 900, sec: 0.04, gain: 0.35 },
    ],
    // A short beep for 3, 2 and 1
    countdown: [
        { wave: 'square', from: 440, to: 440, sec: 0.12, gain: 0.3 },
    ],
    // A longer one, an octave higher, as the round starts
    go: [
        { wave: 'square', from: 880, to: 880, sec: 0.35, gain: 0.3 },
    ],
    // A long, deep crash
    kill: [
        { wave: 'square', from: 240, to: 40, sec: 0.8, gain: 0.5 },
        { noise: 'lowpass', from: 4000, to: 150, sec: 0.9, gain: 0.9 },
    ],
};

// The cues of a player's own bow and catch (see renderShotCue and renderCatchCue in
// PlayerGameObject.js), and of its dash getting ready: heard only by that player, though every
// player sees the bow and catch cues
export const OWN_ONLY_SOUNDS = new Set(['fullCharge', 'break', 'ready', 'catchOpen', 'catchMiss', 'catchReady', 'dashReady']);

// Plays the game's sounds with the Web Audio API. Silent, without errors, until
// unlock() is called from a click or a key, and in a browser without Web Audio.
export class SoundPlayer {
    constructor() {
        this.audioCtx = null;
        this.noiseBuffer = null;
        this.lastStartMs = {}; // by sound name
        this.muted = SoundPlayer.loadMuted();
    }

    // Browsers allow sound only after the user has clicked or pressed a key, so
    // this must be called from the handler of such an event
    unlock() {
        const AudioContext = window.AudioContext ?? window.webkitAudioContext;
        if (!AudioContext) return;
        try {
            this.audioCtx ??= new AudioContext();
        } catch {
            return; // no audio device, for example
        }
        // The browser may also suspend it later. A refusal leaves it suspended,
        // which play() checks.
        if (this.audioCtx.state !== 'running') this.audioCtx.resume().catch(() => {});
    }

    // Plays a sound by its name in SOUNDS, quieter if another player caused it
    play(name, isOwn) {
        // A suspended context would keep the sound and play it once resumed
        if (this.muted || this.audioCtx?.state !== 'running') return;

        const nowMs = performance.now();
        if (nowMs - this.lastStartMs[name] < Constants.SOUND_REPEAT_MS) return;
        this.lastStartMs[name] = nowMs;

        const volume = Constants.SOUND_VOLUME * (isOwn ? 1 : Constants.SOUND_OTHERS_VOLUME_RATIO);
        SOUNDS[name].forEach(layer => this.playLayer(layer, volume));
    }

    playLayer({ wave, noise, from, to, sec, gain, at = 0 }, volume) {
        const ctx = this.audioCtx;
        const start = ctx.currentTime + at;
        const end = start + sec;

        const envelope = ctx.createGain();
        envelope.gain.setValueAtTime(gain * volume, start);
        // An exponential ramp cannot reach 0
        envelope.gain.exponentialRampToValueAtTime(0.0001, end);
        envelope.connect(ctx.destination);

        let source;
        let frequency;
        if (noise) {
            source = ctx.createBufferSource();
            source.buffer = this.getNoiseBuffer();
            const filter = ctx.createBiquadFilter();
            filter.type = noise;
            frequency = filter.frequency;
            source.connect(filter);
            filter.connect(envelope);
        } else {
            source = ctx.createOscillator();
            source.type = wave;
            frequency = source.frequency;
            source.connect(envelope);
        }
        frequency.setValueAtTime(from, start);
        frequency.exponentialRampToValueAtTime(to, end);

        source.start(start);
        source.stop(end);
    }

    // One second of white noise, longer than any layer
    getNoiseBuffer() {
        if (!this.noiseBuffer) {
            const { sampleRate } = this.audioCtx;
            this.noiseBuffer = this.audioCtx.createBuffer(1, sampleRate, sampleRate);
            const samples = this.noiseBuffer.getChannelData(0);
            for (let i = 0; i < samples.length; i++) samples[i] = 2 * Math.random() - 1;
        }
        return this.noiseBuffer;
    }

    setMuted(muted) {
        this.muted = muted;
        try {
            window.localStorage.setItem(MUTED_STORAGE_KEY, String(muted));
        } catch {
            // Storage can be full or turned off: the choice then lasts until the page closes
        }
    }

    static loadMuted() {
        try {
            return window.localStorage.getItem(MUTED_STORAGE_KEY) === 'true';
        } catch {
            return false;
        }
    }
}

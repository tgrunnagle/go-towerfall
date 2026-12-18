import { Constants } from './Constants.js';

// The last step, as the round starts
export const GO_STEP = 'Go!';

// The countdown at the start of each round of a match, from the match state of the server's
// updates, which has the sim time at which it ends. The client does not keep the sim clock, so
// it times the end from when the updates arrived, off by network latency.
export class Countdown {
    constructor() {
        this.reset();
    }

    reset() {
        // Sim time, in ms, at which the last countdown seen ends. Null without one
        this.simEndMs = null;
        // performance.now() time, in ms, of that end
        this.endMs = null;
        // The last step that takeStep() returned
        this.takenStep = null;
    }

    // Takes the match state of an update. The caller leaves out updates older than the last one
    // taken.
    update(match, simTimeMs) {
        const now = performance.now();
        if (match.phase === 'countdown') {
            const endMs = now + match.countdownEndMs - simTimeMs;
            // An update that was held up on its way puts the end too late, so the earliest counts
            this.endMs = match.countdownEndMs === this.simEndMs ? Math.min(this.endMs, endMs) : endMs;
            this.simEndMs = match.countdownEndMs;
        } else if (match.phase === 'playing') {
            if (this.endMs != null) this.endMs = Math.min(this.endMs, now);
        } else {
            // The round is over, or a leave ended the match before it started
            this.reset();
        }
    }

    // What the countdown shows at timestamp: 3, 2 or 1 until its end, GO_STEP for a moment after
    // it, or null
    step(timestamp) {
        if (this.endMs == null) return null;
        const leftMs = this.endMs - timestamp;
        if (leftMs > 0) {
            return String(Math.min(Constants.COUNTDOWN_STEPS, Math.ceil(leftMs / Constants.COUNTDOWN_STEP_MS)));
        }
        return leftMs > -Constants.COUNTDOWN_GO_MS ? GO_STEP : null;
    }

    // The step that started since the last call, or null
    takeStep(timestamp) {
        const step = this.step(timestamp);
        if (step === this.takenStep) return null;
        this.takenStep = step;
        return step;
    }

    // Draws the step large, centred at (x, y)
    draw(canvasCtx, timestamp, x, y) {
        const step = this.step(timestamp);
        if (!step) return;
        canvasCtx.font = Constants.COUNTDOWN_FONT;
        canvasCtx.textAlign = 'center';
        canvasCtx.textBaseline = 'middle';
        // An outline, so that it shows over light and dark maps
        canvasCtx.lineJoin = 'round';
        canvasCtx.lineWidth = Constants.COUNTDOWN_OUTLINE_WIDTH;
        canvasCtx.strokeStyle = Constants.COUNTDOWN_OUTLINE_COLOR;
        canvasCtx.strokeText(step, x, y);
        canvasCtx.fillStyle = Constants.COUNTDOWN_COLOR;
        canvasCtx.fillText(step, x, y);
    }
}

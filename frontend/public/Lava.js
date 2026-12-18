import { Constants } from './Constants.js';
import { isReducedMotion } from './KillEffects.js';

// The lava that rises late in a round of a match with sudden death, from the lava of the
// server's match state. That says when and where the surface starts and ends, in sim time, so
// the client works out where it is now. It does not keep the sim clock, so it counts on from
// when an update arrived, off by network latency.
export class Lava {
    constructor() {
        this.reset();
    }

    reset() {
        // {startMs, endMs, fromY, toY}, or null in a phase or a match without lava
        this.course = null;
        // What to add to a performance.now() time for the sim time
        this.simOffsetMs = 0;
        // Where the surface was when the round ended, and until when it is drawn there, as
        // {surfaceY, untilMs}. Null if there was none
        this.last = null;
    }

    // Takes the lava of the newest match state, undefined without one, and the sim time at
    // which the server read it
    update(course, simTimeMs) {
        if (course) {
            this.last = null;
        } else if (this.course) {
            // It kills nobody any more, but the pause and the replay of the last kill show the
            // moment after it too
            const nowMs = performance.now();
            this.last = { surfaceY: this.surfaceY(nowMs), untilMs: nowMs + Constants.REPLAY_AFTER_MS };
        }
        const isSameRise = course?.startMs === this.course?.startMs;
        this.course = simTimeMs == null ? null : course ?? null;
        if (!this.course) return;
        // An update that took longer to arrive tells an earlier time. The quickest one of a
        // round counts, so that the surface does not jump back
        const offsetMs = simTimeMs - performance.now();
        this.simOffsetMs = isSameRise ? Math.max(this.simOffsetMs, offsetMs) : offsetMs;
    }

    // The y of the surface at timestamp, or null while there is no lava
    surfaceY(timestamp) {
        if (!this.course) return this.last && timestamp <= this.last.untilMs ? this.last.surfaceY : null;
        const { startMs, endMs, fromY, toY } = this.course;
        const risen = (timestamp + this.simOffsetMs - startMs) / (endMs - startMs);
        return risen < 0 ? null : fromY + Math.min(risen, 1) * (toY - fromY);
    }

    // Draws the lava from its surface to the bottom of the canvas. It reaches past the edges,
    // since the shake of a kill moves it
    draw(canvasCtx, timestamp, width, height) {
        const surfaceY = this.surfaceY(timestamp);
        const margin = Constants.SHAKE_MAX_PX;
        const bottom = height + margin;
        if (surfaceY == null || surfaceY >= bottom) return;

        const waveHeight = isReducedMotion() ? 0 : Constants.LAVA_WAVE_HEIGHT_PX;
        const phase = timestamp / 1000 * Constants.LAVA_WAVE_HZ;
        const traceSurface = () => {
            canvasCtx.beginPath();
            for (let x = -margin; x < width + margin + Constants.LAVA_WAVE_STEP_PX; x += Constants.LAVA_WAVE_STEP_PX) {
                canvasCtx.lineTo(x, surfaceY + waveHeight * Math.sin(2 * Math.PI * (x / Constants.LAVA_WAVE_LENGTH_PX + phase)));
            }
        };

        canvasCtx.save();
        traceSurface();
        canvasCtx.lineTo(width + margin, bottom);
        canvasCtx.lineTo(-margin, bottom);
        canvasCtx.closePath();
        canvasCtx.fillStyle = Constants.LAVA_FILL_COLOR;
        canvasCtx.fill();
        traceSurface();
        canvasCtx.lineWidth = Constants.LAVA_SURFACE_LINE_WIDTH;
        canvasCtx.strokeStyle = Constants.LAVA_SURFACE_COLOR;
        canvasCtx.stroke();
        canvasCtx.restore();
    }

    // Whether the lava is about to rise
    isWarning(timestamp) {
        if (!this.course) return false;
        const untilStartMs = this.course.startMs - (timestamp + this.simOffsetMs);
        return untilStartMs > 0 && untilStartMs <= Constants.LAVA_WARNING_MS;
    }

    // Announces the lava, centred at (centerX, centerY), while it is about to rise
    drawWarning(canvasCtx, timestamp, centerX, centerY) {
        if (!this.isWarning(timestamp)) return;

        canvasCtx.font = Constants.LAVA_WARNING_FONT;
        const width = canvasCtx.measureText(Constants.LAVA_WARNING_TEXT).width + 2 * Constants.LAVA_WARNING_PADDING_PX;
        const height = Constants.LAVA_WARNING_HEIGHT_PX;
        canvasCtx.fillStyle = Constants.LAVA_WARNING_BG_COLOR;
        canvasCtx.fillRect(centerX - width / 2, centerY - height / 2, width, height);
        canvasCtx.textAlign = 'center';
        canvasCtx.textBaseline = 'middle';
        canvasCtx.fillStyle = Constants.LAVA_COLOR;
        canvasCtx.fillText(Constants.LAVA_WARNING_TEXT, centerX, centerY);
    }
}

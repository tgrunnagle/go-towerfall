import { Constants } from './Constants.js';

// Whether the system asks for less motion. Read on each call, since the
// setting can change while the game runs.
export function isReducedMotion() {
    return Boolean(globalThis.window?.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
}

// An AnimationsManager animation of square particles thrown from (x, y) in all
// directions, which then fall
export function createBurstAnimation(x, y, color) {
    const startMs = performance.now();
    const size = Constants.KILL_PARTICLE_SIZE_PX;
    const particles = Array.from({ length: Constants.KILL_PARTICLE_COUNT }, (_, i) => {
        // Spread evenly, so that no burst leans to one side
        const angle = 2 * Math.PI * (i + Math.random()) / Constants.KILL_PARTICLE_COUNT;
        const speed = Constants.KILL_PARTICLE_SPEED_PX_SEC * (0.5 + 0.5 * Math.random());
        return { dx: Math.cos(angle) * speed, dy: Math.sin(angle) * speed };
    });

    return (canvasCtx, timestamp) => {
        const sec = Math.max(0, timestamp - startMs) / 1000;
        if (sec >= Constants.KILL_PARTICLE_TIME_SEC) return false;

        canvasCtx.fillStyle = color;
        const fall = Constants.KILL_PARTICLE_GRAVITY_PX_SEC2 * sec * sec / 2;
        particles.forEach(({ dx, dy }) => {
            canvasCtx.fillRect(x + dx * sec - size / 2, y + dy * sec + fall - size / 2, size, size);
        });
        return true;
    };
}

// When a kill shakes the drawn world and holds it still. It only says how to
// draw the world: GameStateManager.renderWorld() does so.
export class Impact {
    constructor() {
        this.reset();
    }

    reset() {
        this.shakeStartMs = null;
        this.pauseStartMs = null;
    }

    // Restarts the shake, and starts a hit-pause if pauses is set. A kill during
    // a hit-pause does not make it longer.
    start(nowMs, pauses) {
        this.shakeStartMs = nowMs;
        if (pauses && !this.isPaused(nowMs)) this.pauseStartMs = nowMs;
    }

    isPaused(timestamp) {
        return this.pauseStartMs !== null && timestamp - this.pauseStartMs < Constants.HIT_PAUSE_MS;
    }

    // How far to move the drawn world, never further than SHAKE_MAX_PX in all
    shakeOffset(timestamp) {
        if (this.shakeStartMs === null) return { x: 0, y: 0 };

        const sec = Math.max(0, timestamp - this.shakeStartMs) / 1000;
        const fade = Math.max(0, 1 - sec / Constants.SHAKE_TIME_SEC);
        const reach = Constants.SHAKE_MAX_PX * Math.SQRT1_2 * fade;
        // Different rates, so that the world does not swing along one line
        return {
            x: reach * Math.cos(2 * Math.PI * Constants.SHAKE_X_HZ * sec),
            y: reach * Math.cos(2 * Math.PI * Constants.SHAKE_Y_HZ * sec),
        };
    }
}

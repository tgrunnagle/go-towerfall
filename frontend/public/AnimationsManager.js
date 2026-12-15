/**
 * Manages and renders short-lived animations on a canvas context.
 */

import { Constants } from './Constants.js';

// The flash of a caught arrow
export const createCatchFlash = (x, y) => createFadingRing(x, y, {
    timeSec: Constants.CATCH_FLASH_TIME_SEC,
    fromRadius: Constants.CATCH_FLASH_MIN_RADIUS_PX,
    toRadius: Constants.CATCH_FLASH_MAX_RADIUS_PX,
    color: Constants.CATCH_FLASH_COLOR,
});

// The pop of a shield: its bubble, as it bursts
export const createShieldPop = (x, y) => createFadingRing(x, y, {
    timeSec: Constants.SHIELD_POP_TIME_SEC,
    fromRadius: Constants.SHIELD_POP_MIN_RADIUS_PX,
    toRadius: Constants.SHIELD_POP_MAX_RADIUS_PX,
    color: Constants.SHIELD_BUBBLE_COLOR,
});

// A ring that closes in on a player that a swap put at (x, y)
export const createSwapRing = (x, y) => createFadingRing(x, y, {
    timeSec: Constants.SWAP_RING_TIME_SEC,
    fromRadius: Constants.SWAP_RING_MAX_RADIUS_PX,
    toRadius: Constants.SWAP_RING_MIN_RADIUS_PX,
    color: Constants.SWAP_COLOR,
});

// The puff at one end of a blink: clouds that drift out from (x, y), shrink and fade
export function createBlinkPuff(x, y) {
    const startMs = performance.now();

    return (canvasCtx, timestamp) => {
        const progress = Math.max(0, timestamp - startMs) / 1000 / Constants.BLINK_PUFF_TIME_SEC;
        if (progress >= 1) return false;

        canvasCtx.save();
        canvasCtx.globalAlpha = 1 - progress;
        canvasCtx.fillStyle = Constants.BLINK_COLOR;
        for (let i = 0; i < Constants.BLINK_PUFF_CLOUDS; i++) {
            const angle = i / Constants.BLINK_PUFF_CLOUDS * Math.PI * 2;
            const distance = progress * Constants.BLINK_PUFF_SPREAD_PX;
            canvasCtx.beginPath();
            canvasCtx.arc(x + Math.cos(angle) * distance, y + Math.sin(angle) * distance,
                Constants.BLINK_PUFF_CLOUD_RADIUS_PX * (1 - progress / 2), 0, Math.PI * 2);
            canvasCtx.fill();
        }
        canvasCtx.restore();
        return true;
    };
}

// An animation of a ring around (x, y) that grows or closes in, and fades
function createFadingRing(x, y, { timeSec, fromRadius, toRadius, color }) {
    const startMs = performance.now();

    return (canvasCtx, timestamp) => {
        const progress = Math.max(0, timestamp - startMs) / 1000 / timeSec;
        if (progress >= 1) return false;

        canvasCtx.save();
        canvasCtx.globalAlpha = 1 - progress;
        canvasCtx.strokeStyle = color;
        canvasCtx.lineWidth = 5;
        canvasCtx.beginPath();
        canvasCtx.arc(x, y, fromRadius + progress * (toRadius - fromRadius), 0, Math.PI * 2);
        canvasCtx.stroke();
        canvasCtx.restore();
        return true;
    };
}

// An animation of a ring that grows from (x, y) to exactly radius, the reach of an
// explosion, and fades
export function createExplosionRing(x, y, radius) {
    const startMs = performance.now();

    return (canvasCtx, timestamp) => {
        const sec = Math.max(0, timestamp - startMs) / 1000;
        if (sec >= Constants.EXPLOSION_TIME_SEC) return false;

        const alpha = 1 - sec / Constants.EXPLOSION_TIME_SEC;
        canvasCtx.save();
        canvasCtx.beginPath();
        canvasCtx.arc(x, y, radius * Math.min(1, sec / Constants.EXPLOSION_GROW_SEC), 0, Math.PI * 2);
        canvasCtx.fillStyle = Constants.EXPLOSION_COLOR;
        canvasCtx.globalAlpha = alpha * Constants.EXPLOSION_FILL_ALPHA;
        canvasCtx.fill();
        canvasCtx.strokeStyle = Constants.EXPLOSION_COLOR;
        canvasCtx.lineWidth = Constants.EXPLOSION_LINE_WIDTH;
        canvasCtx.globalAlpha = alpha;
        canvasCtx.stroke();
        canvasCtx.restore();
        return true;
    };
}

export class AnimationsManager {
    constructor() {
        this.animations = new Set();
        this.render = this.render.bind(this);
    }

    /**
     * Register a new animation to be rendered.
     * @param {Function} animationFunction - Function that returns true while animation is active, false when complete
     */
    registerAnimation(animationFunction) {
        if (!animationFunction) return;
        this.animations.add(animationFunction);
    }

    createCollisionAnimation(data) {
        const startTime = performance.now();

        const blinkAnimation = (canvasCtx, timestamp) => {

            canvasCtx.fillStyle = '#cf4c19';
            canvasCtx.beginPath();
            canvasCtx.arc(data.x, data.y, 2, 0, Math.PI * 2);
            canvasCtx.fill();
            // debugger;

            return (timestamp - startTime) / 1000.0 < Constants.COLLISION_ANIMATION_TIME_SEC;
        };

        this.registerAnimation(blinkAnimation);
    }

    /**
     * Creates a blinking animation for a game object.
     * @param {Object} gameObject - The game object to blink
     * @param {number} duration - Duration in milliseconds
     * @param {number} blinkRate - Rate of blinking in milliseconds
     */
    createBlinkAnimation(gameObject, duration, blinkRate = 100) {
        const startTime = performance.now();
        let visible = true;
        let lastToggle = startTime;

        const blinkAnimation = (canvasCtx, timestamp) => {
            if (timestamp - startTime >= duration) {
                return false; // Animation complete
            }

            // Toggle visibility based on blink rate
            if (timestamp - lastToggle >= blinkRate) {
                visible = !visible;
                lastToggle = timestamp;
            }

            if (visible) {
                // TODO player object does not render if it is dead
                gameObject.render(canvasCtx);
            }

            return true; // Animation still active
        };

        this.registerAnimation(blinkAnimation);
    }

    /**
     * Render game objects and all active animations.
     * @param {number} timestamp - Current animation frame timestamp
     */
    render(canvasCtx, timestamp) {

        // Then render all active animations and remove completed ones
        for (const animation of this.animations) {
            const isActive = animation(canvasCtx, timestamp);
            if (!isActive) {
                this.animations.delete(animation);
            }
        }
    }

    reset() {
        this.animations.clear();
    }
}

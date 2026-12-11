import { GameObjectWithPosition } from "./GameObject.js";
import { Constants } from "../Constants.js";

export class PlayerGameObject extends GameObjectWithPosition {
    constructor(serverState, clientState) {
        super(serverState, clientState);
        this.getPlayerColor = this.getPlayerColor.bind(this);
        this.render = this.render.bind(this);
        this.dead = false;
        // The shot indicator in progress: null, { phase: 'charging', startMs }
        // or { phase: 'broken', startMs }, timed with performance.now(). The
        // first state seen only sets a baseline, so a player seen mid-charge or
        // mid-cooldown shows nothing until its next transition.
        this.shotIndicator = null;
    }

    setServerState(state, key = null) {
        if (!key) {
            this.updateShotIndicator(this.serverState, state || {});
        }
        super.setServerState(state, key);
    }

    // The client cannot read the server's clock, so the indicator times itself
    // from when it sees each transition, off by network latency.
    updateShotIndicator(prev, next) {
        const wasShooting = prev.sht === true;
        const isShooting = next.sht === true;

        if (next.dead) {
            this.shotIndicator = null;
        } else if (!wasShooting && isShooting) {
            this.shotIndicator = { phase: 'charging', startMs: performance.now() };
        } else if (wasShooting && !isShooting) {
            this.shotIndicator = PlayerGameObject.isShotBreak(prev, next)
                ? { phase: 'broken', startMs: performance.now() }
                : null;
        }
    }

    // A break stops the shot with a new shot cooldown and no arrow fired. A
    // release fires an arrow (the count drops) and a cancel or a death leaves
    // shcd alone. A room reset (the server's PlayerGameObject.Reset) also ends
    // the shot and moves shcd, but only to the reset time, and refills the
    // arrows; a break sets shcd at least full charge plus the over-charge
    // allowance plus the cooldown after the shot started. shts and shcd are
    // both server times, so comparing them is safe.
    static isShotBreak(prev, next) {
        if (next.shcd == null || next.shcd === prev.shcd) return false;
        if ((next.ac ?? 0) < (prev.ac ?? 0)) return false;
        if (prev.shts == null) return true;
        const minBreakCooldownEndMs = (Constants.SHOT_FULL_CHARGE_SEC
            + Constants.SHOT_OVERCHARGE_BREAK_SEC
            + Constants.SHOT_BREAK_COOLDOWN_SEC) * 1000;
        return next.shcd - prev.shts >= minBreakCooldownEndMs;
    }

    // Utility functions
    getPlayerColor() {
        const id = this.serverState['id']
        if (!id) return '#3498db'; // Default blue

        // Simple hash function to generate a color from player ID
        let hash = 0;
        for (let i = 0; i < id.length; i++) {
            hash = id.charCodeAt(i) + ((hash << 5) - hash);
        }

        // Convert to hex color
        let color = '#';
        for (let i = 0; i < 3; i++) {
            const value = (hash >> (i * 8)) & 0xFF;
            color += ('00' + value.toString(16)).slice(-2);
        }

        return color;
    }

    render(canvasCtx, timestamp) {
        if (this.serverState.dead) {
            return; // Don't render dead players
        }

        this.renderInternal(canvasCtx, timestamp);
    }

    renderInternal(canvasCtx, timestamp) {
        // Interpolate object position
        const { predictedX, predictedY } = this.interpPosition(timestamp);

        const playerRadius = this.serverState.rad || 20.0;

        // Draw a player as a circle
        canvasCtx.beginPath();
        canvasCtx.arc(predictedX, predictedY, playerRadius, 0, Math.PI * 2);
        canvasCtx.fillStyle = this.getPlayerColor();
        canvasCtx.fill();

        // Drawn before the name and arrow count so they stay readable over it
        this.renderShotIndicator(canvasCtx, timestamp, predictedX, predictedY, playerRadius);

        // Draw player name
        canvasCtx.fillStyle = '#000';
        canvasCtx.font = '12px Arial';
        canvasCtx.textAlign = 'center';
        canvasCtx.fillText(this.serverState.name, predictedX, predictedY - playerRadius - 5);

        // Draw arrow count
        const arrowCount = this.serverState.ac || 0;
        const arrowSpacing = 8;
        for (let i = 0; i < arrowCount; i++) {
            canvasCtx.beginPath();
            canvasCtx.moveTo(predictedX - playerRadius + i * arrowSpacing, predictedY - playerRadius - 15);
            canvasCtx.lineTo(predictedX - playerRadius + i * arrowSpacing + 4, predictedY - playerRadius - 20);
            canvasCtx.strokeStyle = '#000';
            canvasCtx.lineWidth = 2;
            canvasCtx.stroke();
        }

        // Draw velocity indicator
        if (this.serverState.dx !== 0 || this.serverState.dy !== 0) {
            canvasCtx.beginPath();
            canvasCtx.moveTo(predictedX, predictedY);
            canvasCtx.lineTo(
                predictedX + this.serverState.dx / 10,
                predictedY + this.serverState.dy / 10,
            ); // Scale down for better visualization
            canvasCtx.strokeStyle = '#FF0000';
            canvasCtx.lineWidth = 2;
            canvasCtx.stroke();
        }

        // Draw direction indicator
        const dir = this.interpDirection();
        if (dir != null) {
            canvasCtx.beginPath();
            canvasCtx.moveTo(predictedX, predictedY);
            canvasCtx.lineTo(
                predictedX + Math.cos(dir) * (playerRadius + 4),
                predictedY + Math.sin(dir) * (playerRadius + 4)
            );
            canvasCtx.strokeStyle = '#0000FF';
            canvasCtx.lineWidth = 2;
            canvasCtx.stroke();
        }

        // Highlight current player
        if (this.clientState.isCurrentPlayer) {
            canvasCtx.beginPath();
            canvasCtx.arc(predictedX, predictedY, playerRadius + 4, 0, Math.PI * 2);
            canvasCtx.strokeStyle = '#00FF00';
            canvasCtx.lineWidth = 2;
            canvasCtx.stroke();
        }

        this.clientState.rendersSinceUpdate++;
    }

    // Draws the shot indicator: an arc that fills while the shot charges, turns
    // the warning colour and drains to the break once fully charged, and after a
    // break flashes, then drains in a muted colour over the shot cooldown.
    renderShotIndicator(canvasCtx, timestamp, x, y, playerRadius) {
        const indicator = this.shotIndicator;
        if (!indicator) return;

        const now = timestamp ?? performance.now();
        const elapsedSec = Math.max(0, (now - indicator.startMs) / 1000.0);
        const ringRadius = playerRadius + Constants.SHOT_INDICATOR_RING_OFFSET;

        if (indicator.phase === 'charging') {
            const fullSec = Constants.SHOT_FULL_CHARGE_SEC;
            const breakSec = fullSec + Constants.SHOT_OVERCHARGE_BREAK_SEC;
            if (elapsedSec < fullSec) {
                this.drawIndicatorArc(canvasCtx, x, y, ringRadius, elapsedSec / fullSec,
                    Constants.SHOT_INDICATOR_CHARGING_COLOR);
            } else if (elapsedSec < breakSec) {
                this.drawIndicatorArc(canvasCtx, x, y, ringRadius,
                    (breakSec - elapsedSec) / Constants.SHOT_OVERCHARGE_BREAK_SEC,
                    Constants.SHOT_INDICATOR_FULL_COLOR);
            }
            // Past the countdown the arc stays gone until the server ends the shot
            return;
        }

        // broken
        const cooldownSec = Constants.SHOT_BREAK_COOLDOWN_SEC;
        if (elapsedSec >= cooldownSec) {
            this.shotIndicator = null;
            return;
        }
        if (elapsedSec < Constants.SHOT_INDICATOR_BROKEN_FLASH_SEC) {
            this.drawBrokenFlash(canvasCtx, x, y, ringRadius);
            return;
        }
        this.drawIndicatorArc(canvasCtx, x, y, ringRadius, (cooldownSec - elapsedSec) / cooldownSec,
            Constants.SHOT_INDICATOR_COOLDOWN_COLOR);
    }

    // Draws a faint full ring and, over it, an arc covering fraction of the ring
    // clockwise from the top.
    drawIndicatorArc(canvasCtx, x, y, ringRadius, fraction, color) {
        const start = -Math.PI / 2;
        canvasCtx.lineWidth = Constants.SHOT_INDICATOR_LINE_WIDTH;

        canvasCtx.beginPath();
        canvasCtx.arc(x, y, ringRadius, 0, Math.PI * 2);
        canvasCtx.strokeStyle = Constants.SHOT_INDICATOR_TRACK_COLOR;
        canvasCtx.stroke();

        const clamped = Math.min(Math.max(fraction, 0), 1);
        if (clamped <= 0) return;
        canvasCtx.beginPath();
        canvasCtx.arc(x, y, ringRadius, start, start + clamped * Math.PI * 2);
        canvasCtx.strokeStyle = color;
        canvasCtx.stroke();
    }

    // Draws the "broken" flash: a full ring with a cross through the player.
    drawBrokenFlash(canvasCtx, x, y, ringRadius) {
        canvasCtx.strokeStyle = Constants.SHOT_INDICATOR_BROKEN_COLOR;
        canvasCtx.lineWidth = Constants.SHOT_INDICATOR_LINE_WIDTH;

        canvasCtx.beginPath();
        canvasCtx.arc(x, y, ringRadius, 0, Math.PI * 2);
        canvasCtx.stroke();

        const d = ringRadius * Math.SQRT1_2;
        canvasCtx.beginPath();
        canvasCtx.moveTo(x - d, y - d);
        canvasCtx.lineTo(x + d, y + d);
        canvasCtx.moveTo(x + d, y - d);
        canvasCtx.lineTo(x - d, y + d);
        canvasCtx.stroke();
    }

    onDiedAnimation(eventData) {

        const startTime = performance.now();
        let visible = true;
        let lastToggle = startTime;

        const blinkAnimation = (canvasCtx, timestamp) => {
            if ((timestamp - startTime) / 1000.0 >= Constants.PLAYER_DIED_ANIMATION_TIME_SEC) {
                return false; // Animation complete
            }

            // Toggle visibility based on blink rate
            if ((timestamp - lastToggle) / 1000.0 >= Constants.PLAYER_DIED_ANIMATION_BLINK_RATE_SEC) {
                visible = !visible;
                lastToggle = timestamp;
            }

            if (visible) {
                this.renderInternal(canvasCtx, timestamp);
            }

            return true; // Animation still active
        };

        return blinkAnimation;
    }
}

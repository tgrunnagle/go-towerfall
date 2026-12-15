import { GameObjectWithPosition } from './GameObject.js';
import { Constants } from '../Constants.js';
import { itemKind } from '../ItemKinds.js';
import { ART_SCALE, FRAMES, sprites } from '../Sprites.js';

export class ArrowGameObject extends GameObjectWithPosition {
    constructor(serverState, clientState) {
        super(serverState, clientState);
        this.render = this.render.bind(this);
        // Last direction the server sent, kept once the arrow lands and its state
        // has none. Straight down for an arrow first seen already landed.
        this.flightDir = this.serverState.dir ?? Math.PI / 2;
        // When the client saw the arrow land (performance.now()), null for one
        // in flight or first seen landed
        this.landedMs = null;
    }

    setServerState(state, key = null) {
        if (!key && ArrowGameObject.isLanding(this.serverState, state || {})) {
            this.landedMs = performance.now();
        }
        super.setServerState(state, key);
        this.flightDir = this.serverState.dir ?? this.flightDir;
    }

    static isLanding(prev, next) {
        return !prev.ag && next.ag === true;
    }

    changeSounds(prev, next) {
        const sounds = [];
        // Several bounces between two updates make one sound
        if ((next.bnc ?? 0) > (prev.bnc ?? 0)) sounds.push('bounce');
        if (ArrowGameObject.isLanding(prev, next)) sounds.push('landing');
        return sounds;
    }

    // Whether an item gave it a power, of any kind. A used-up one is an ordinary arrow
    isSpecial() {
        return Boolean(this.serverState.kind);
    }

    // How opaque it is drawn
    alpha() {
        return (this.isSpecial() && itemKind(this.serverState.kind).arrowAlpha) || 1;
    }

    // Whoever shot it
    soundPlayerId() {
        return this.serverState.own;
    }

    render(canvasCtx, timestamp) {
        // Don't render if destroyed
        if (this.serverState.destroyed) {
            return;
        }

        const { predictedX, predictedY } = this.interpPosition(timestamp);
        if (sprites.isLoaded('items')) {
            this.drawSprite(canvasCtx, timestamp, predictedX, predictedY);
        } else {
            this.drawPlain(canvasCtx, predictedX, predictedY);
        }
        const { kind, ag } = this.serverState;
        if (ag) itemKind(kind).drawOnLanded?.(canvasCtx, predictedX, predictedY, this.serverState, timestamp);

        this.clientState.rendersSinceUpdate++;
    }

    // The tail is at the arrow's position and the tip ahead of it, like the
    // server's hitbox
    drawSprite(canvasCtx, timestamp, x, y) {
        const frame = this.isSpecial() ? itemKind(this.serverState.kind).arrowFrame : 'arrow';
        canvasCtx.save();
        canvasCtx.globalAlpha = this.alpha();
        canvasCtx.translate(x, y);
        canvasCtx.rotate(this.flightDir);
        const quiver = this.quiverAngle(timestamp);
        if (quiver) {
            // The tip is stuck in the wall, so the quiver turns around it
            const length = FRAMES[frame].w * ART_SCALE;
            canvasCtx.translate(length, 0);
            canvasCtx.rotate(quiver);
            canvasCtx.translate(-length, 0);
        }
        sprites.draw(canvasCtx, frame, 0, -FRAMES[frame].h * ART_SCALE / 2);
        canvasCtx.restore();
    }

    // How far a landed arrow is turned from its flight direction, swinging to
    // both sides and settling at 0
    quiverAngle(timestamp) {
        if (this.landedMs === null) return 0;
        const sec = Math.max(0, timestamp - this.landedMs) / 1000;
        const fade = Math.max(0, 1 - sec / Constants.ARROW_QUIVER_TIME_SEC);
        return Constants.ARROW_QUIVER_MAX_RAD * fade * Math.sin(2 * Math.PI * Constants.ARROW_QUIVER_HZ * sec);
    }

    // Drawn until the sprites are loaded
    drawPlain(canvasCtx, predictedX, predictedY) {
        const dir = this.interpDirection();

        // Check if arrow is grounded
        const isGrounded = this.getStatePreferClient('ag');

        if (isGrounded) {
            // Draw an 'X' for grounded arrows
            const size = 6;
            canvasCtx.beginPath();
            canvasCtx.strokeStyle = '#000000';
            canvasCtx.lineWidth = 2;
            
            // Draw first line of X
            canvasCtx.moveTo(predictedX - size, predictedY - size);
            canvasCtx.lineTo(predictedX + size, predictedY + size);
            
            // Draw second line of X
            canvasCtx.moveTo(predictedX + size, predictedY - size);
            canvasCtx.lineTo(predictedX - size, predictedY + size);
            
            canvasCtx.stroke();
        } else {
            // Draw arrow as triangle pointed in direction of travel
            const arrowLength = 12;
            const arrowWidth = 4;

            canvasCtx.save();
            canvasCtx.globalAlpha = this.alpha();
            canvasCtx.translate(predictedX, predictedY);
            canvasCtx.rotate(dir);

            canvasCtx.beginPath();
            canvasCtx.moveTo(arrowLength, 0);  // tip
            canvasCtx.lineTo(-arrowLength, arrowWidth);  // bottom right
            canvasCtx.lineTo(-arrowLength, -arrowWidth); // bottom left
            canvasCtx.closePath();

            canvasCtx.fillStyle = this.isSpecial() ? itemKind(this.serverState.kind).arrowPlainColor : '#000000';
            canvasCtx.fill();
            
            canvasCtx.restore();
        }
    }

    onDestroyAnimation(eventData) {
        const x = eventData["x"];
        const y = eventData["y"];
        if (x == null || y == null) {
            return null;
        }
        const startingTime = performance.now();

        return (ctx, timestamp) => {
            const timeSeconds = (timestamp - startingTime) / 1000.0;
            const ratio = timeSeconds / Constants.ARROW_DESTROY_ANIMATION_TIME;
            
            // Draw expanding 'X'
            const size = ratio * 12;  // Max size of 12px
            ctx.beginPath();
            ctx.strokeStyle = '#ff6666';
            ctx.lineWidth = 2;
            
            ctx.moveTo(x - size, y - size);
            ctx.lineTo(x + size, y + size);
            ctx.moveTo(x + size, y - size);
            ctx.lineTo(x - size, y + size);
            
            ctx.stroke();

            return ratio < 1.0;  // Return false when animation is complete
        };
    }
}

import { GameObjectWithPosition } from './GameObject.js';
import { Constants } from '../Constants.js';
import { ART_SCALE, FRAMES, sprites } from '../Sprites.js';

export class ArrowGameObject extends GameObjectWithPosition {
    constructor(serverState, clientState) {
        super(serverState, clientState);
        this.render = this.render.bind(this);
        // Last direction the server sent, kept once the arrow lands and its state
        // has none. Straight down for an arrow first seen already landed.
        this.flightDir = this.serverState.dir ?? Math.PI / 2;
    }

    setServerState(state, key = null) {
        super.setServerState(state, key);
        this.flightDir = this.serverState.dir ?? this.flightDir;
    }

    render(canvasCtx, timestamp) {
        // Don't render if destroyed
        if (this.serverState.destroyed) {
            return;
        }

        const { predictedX, predictedY } = this.interpPosition(timestamp);
        if (sprites.isLoaded('items')) {
            this.drawSprite(canvasCtx, predictedX, predictedY);
        } else {
            this.drawPlain(canvasCtx, predictedX, predictedY);
        }

        this.clientState.rendersSinceUpdate++;
    }

    // The tail is at the arrow's position and the tip ahead of it, like the
    // server's hitbox
    drawSprite(canvasCtx, x, y) {
        canvasCtx.save();
        canvasCtx.translate(x, y);
        canvasCtx.rotate(this.flightDir);
        sprites.draw(canvasCtx, 'arrow', 0, -FRAMES.arrow.h * ART_SCALE / 2);
        canvasCtx.restore();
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
            canvasCtx.translate(predictedX, predictedY);
            canvasCtx.rotate(dir);

            canvasCtx.beginPath();
            canvasCtx.moveTo(arrowLength, 0);  // tip
            canvasCtx.lineTo(-arrowLength, arrowWidth);  // bottom right
            canvasCtx.lineTo(-arrowLength, -arrowWidth); // bottom left
            canvasCtx.closePath();

            canvasCtx.fillStyle = '#000000';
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

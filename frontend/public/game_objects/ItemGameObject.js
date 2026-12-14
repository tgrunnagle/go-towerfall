import { GameObject } from './GameObject.js';
import { Constants } from '../Constants.js';
import { ART_SCALE, FRAMES, sprites } from '../Sprites.js';

// Art pixel row of the bomb frame in the middle of the bomb's body, below its fuse
const BOMB_CENTRE_Y = 10;

// An item that lies in the arena until a player touches it. A bomb is the only kind.
export class ItemGameObject extends GameObject {
    // Bobs up and down around its place on the server, which does not move
    render(canvasCtx, timestamp) {
        const { x, y: restY, rad } = this.serverState;
        const y = restY + Constants.ITEM_BOB_PX * Math.sin(2 * Math.PI * Constants.ITEM_BOB_HZ * timestamp / 1000);
        if (sprites.isLoaded('items')) {
            sprites.draw(canvasCtx, 'bomb', x - FRAMES.bomb.w * ART_SCALE / 2, y - BOMB_CENTRE_Y * ART_SCALE);
        } else {
            drawPlainBomb(canvasCtx, x, y, rad);
        }
    }
}

// A bomb drawn until the sprites are loaded: a disc with a fuse
export function drawPlainBomb(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.BOMB_PLAIN_COLOR;
    canvasCtx.fill();
    canvasCtx.beginPath();
    canvasCtx.moveTo(x, y - radius);
    canvasCtx.lineTo(x + radius / 2, y - radius * 1.5);
    canvasCtx.strokeStyle = Constants.BOMB_PLAIN_FUSE_COLOR;
    canvasCtx.lineWidth = 2;
    canvasCtx.stroke();
}

import { GameObject } from './GameObject.js';
import { Constants } from '../Constants.js';
import { DEFAULT_THEME } from '../RoomThemes.js';
import { sprites } from '../Sprites.js';

// A cell of a map that does something to a player who touches it: a jump pad or spikes.
// It never changes, and its state has the cell's top left corner, x and y, and its size, w
// and h. GameStateManager draws every tile over the blocks and under every other object, so
// its render() stays empty.
export class TileGameObject extends GameObject {
    // Draws the tile with the art of a room theme, or a plain shape until the tiles are loaded
    drawTile(canvasCtx, timestamp, theme = DEFAULT_THEME) {
        const { x, y } = this.serverState;
        if (sprites.isLoaded('tiles')) {
            sprites.draw(canvasCtx, theme + this.tileName(timestamp), x, y);
        } else {
            this.drawPlain(canvasCtx, timestamp);
        }
    }

    // The grid cell of the tile, as [column, row]
    cell() {
        return [Math.floor(this.serverState.x / Constants.BLOCK_CELL_PX), Math.floor(this.serverState.y / Constants.BLOCK_CELL_PX)];
    }

    // The tile's name in TILES of Sprites.js
    tileName() {
        return '';
    }

    // The optional feature that turns the tile off, named as in the room's disabledFeatures
    feature() {
        return '';
    }

    drawPlain() {}
}

// A jump pad, which throws up a player who lands on it
export class JumpPadGameObject extends TileGameObject {
    constructor(serverState, clientState) {
        super(serverState, clientState);
        this.thrownAtMs = null;
    }

    // Opens the pad: it has thrown somebody up at timestamp
    throwSomebody(timestamp) {
        this.thrownAtMs = timestamp;
    }

    isOpen(timestamp) {
        return this.thrownAtMs !== null && timestamp >= this.thrownAtMs
            && timestamp - this.thrownAtMs < Constants.JUMP_PAD_OPEN_MS;
    }

    tileName(timestamp) {
        return this.isOpen(timestamp) ? 'JumpPadUp' : 'JumpPad';
    }

    feature() {
        return 'jump_pads';
    }

    // A foot, and a plate on it that springs up while the pad is open
    drawPlain(canvasCtx, timestamp) {
        const { x, y, w, h } = this.serverState;
        canvasCtx.fillStyle = Constants.JUMP_PAD_PLAIN_FOOT_COLOR;
        canvasCtx.fillRect(x, y + h * 0.8, w, h * 0.2);
        canvasCtx.fillStyle = Constants.JUMP_PAD_PLAIN_COLOR;
        canvasCtx.fillRect(x + w * 0.1, y + (this.isOpen(timestamp) ? 0 : h * 0.3), w * 0.8, h * 0.2);
    }
}

// Spikes, which kill a player who touches them
export class SpikesGameObject extends TileGameObject {
    tileName() {
        return 'Spikes';
    }

    feature() {
        return 'spikes';
    }

    // Three spikes
    drawPlain(canvasCtx) {
        const { x, y, w, h } = this.serverState;
        canvasCtx.fillStyle = Constants.SPIKES_PLAIN_COLOR;
        canvasCtx.beginPath();
        for (let i = 0; i < 3; i++) {
            canvasCtx.moveTo(x + w * i / 3, y + h);
            canvasCtx.lineTo(x + w * (i + 0.5) / 3, y + h * 0.1);
            canvasCtx.lineTo(x + w * (i + 1) / 3, y + h);
        }
        canvasCtx.closePath();
        canvasCtx.fill();
    }
}

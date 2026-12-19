import { GameObject } from './GameObject.js';
import { Constants } from '../Constants.js';
import { isReducedMotion } from '../KillEffects.js';
import { DEFAULT_THEME, ROOM_THEMES } from '../RoomThemes.js';
import { sprites } from '../Sprites.js';

// A crumbling platform: a run of cells of a map in one row, solid like a block until a player has
// rested on it, then gone for a while. Its state has the corner points pts, like a block's, gone,
// and goesMs, the sim time at which it goes, or 0 while nobody has set it off. It changes, so
// BlockLayer does not draw it: GameStateManager draws it over the blocks and under every other
// object, and its render() stays empty.
export class CrumbleGameObject extends GameObject {
    // The platform's rectangle, as {x, y, w, h}
    bounds() {
        const points = this.serverState.pts ?? [];
        if (points.length === 0) return { x: 0, y: 0, w: 0, h: 0 };
        const xs = points.map(point => point.X);
        const ys = points.map(point => point.Y);
        const [x, y] = [Math.min(...xs), Math.min(...ys)];
        return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
    }

    // The grid cells of the platform, as [column, row]
    cells() {
        const { x, y, w, h } = this.bounds();
        const size = Constants.BLOCK_CELL_PX;
        const cells = [];
        for (let row = Math.floor(y / size); row < Math.ceil((y + h) / size); row++) {
            for (let column = Math.floor(x / size); column < Math.ceil((x + w) / size); column++) {
                cells.push([column, row]);
            }
        }
        return cells;
    }

    // The time until it goes, or null while nobody has set it off and once it has gone. goesMs is
    // on the server's sim clock, which has gone on since the update that carried the state
    goesInMs(timestamp) {
        const { gone, goesMs } = this.serverState;
        const { simTimeMs, lastUpdateFromServer } = this.clientState;
        if (gone || !goesMs || simTimeMs == null) return null;
        return goesMs - simTimeMs - ((timestamp ?? performance.now()) - lastUpdateFromServer);
    }

    // Whether it shakes: between being set off and going
    isShaking(timestamp) {
        const leftMs = this.goesInMs(timestamp);
        return leftMs !== null && leftMs > 0;
    }

    // How far it is moved to the side at timestamp, left and right in turn while it shakes, and
    // 0 when it does not or the person asked for reduced motion
    shakeOffset(timestamp) {
        if (!this.isShaking(timestamp) || isReducedMotion()) return 0;
        const step = Math.floor(timestamp / Constants.CRUMBLE_SHAKE_STEP_MS);
        return step % 2 === 0 ? -Constants.CRUMBLE_SHAKE_PX : Constants.CRUMBLE_SHAKE_PX;
    }

    // The tile of each of the platform's cells, in the order of cells(): its ends, and its
    // two middles in turn between them
    static cellTiles(count) {
        return Array.from({ length: count }, (_, index) => {
            if (index === 0) return 'CrumbleLeft';
            if (index === count - 1) return 'CrumbleRight';
            return index % 2 ? 'Crumble1' : 'Crumble0';
        });
    }

    // Draws the platform with the art of a room theme, or plain until the tiles are loaded: its
    // cells with cracks, unless the theme leaves them out, or only its outline while it is gone
    drawCrumble(canvasCtx, timestamp, theme = DEFAULT_THEME) {
        const { x, y, w, h } = this.bounds();
        const look = ROOM_THEMES[theme] ?? {};
        if (this.serverState.gone) {
            canvasCtx.strokeStyle = look.crumbleOutlineColor ?? Constants.CRUMBLE_OUTLINE_COLOR;
            canvasCtx.lineWidth = 1;
            canvasCtx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
            return;
        }

        const dx = this.shakeOffset(timestamp);
        const size = Constants.BLOCK_CELL_PX;
        const cells = this.cells();
        const tiles = CrumbleGameObject.cellTiles(cells.length);
        const tilesLoaded = sprites.isLoaded('tiles');
        cells.forEach(([column, row], index) => {
            const [cellX, cellY] = [column * size + dx, row * size];
            if (tilesLoaded) {
                sprites.draw(canvasCtx, theme + tiles[index], cellX, cellY);
            } else {
                canvasCtx.fillStyle = Constants.CRUMBLE_PLAIN_COLOR;
                canvasCtx.fillRect(cellX, cellY, size, size);
            }
        });
        // Without the tiles every theme shows the cracks, which are all that tells the plain
        // cells from a block's
        if (tilesLoaded && look.crumbleCracks === false) return;
        // A crack through every cell, zigzagging down
        canvasCtx.strokeStyle = Constants.CRUMBLE_CRACK_COLOR;
        canvasCtx.lineWidth = Constants.CRUMBLE_CRACK_WIDTH;
        canvasCtx.beginPath();
        for (let cellX = x + dx; cellX < x + dx + w; cellX += size) {
            canvasCtx.moveTo(cellX + size * 0.45, y);
            canvasCtx.lineTo(cellX + size * 0.3, y + h * 0.4);
            canvasCtx.lineTo(cellX + size * 0.6, y + h * 0.65);
            canvasCtx.lineTo(cellX + size * 0.5, y + h);
        }
        canvasCtx.stroke();
    }

    // It goes with a crash
    changeSounds(prev, next) {
        return !prev.gone && next.gone ? ['crumble'] : [];
    }
}

import { Constants } from './Constants.js';
import { DEFAULT_THEME, ROOM_THEMES } from './RoomThemes.js';
import { backdropSheet, sprites } from './Sprites.js';

// The grid cells, as [column, row], of a block's polygon, or null if it is not a
// rectangle whose sides lie on the grid
export function gridCells(points) {
    if (points?.length !== 4) return null;

    const size = Constants.BLOCK_CELL_PX;
    const xs = points.map(point => point.X);
    const ys = points.map(point => point.Y);
    const [left, right] = [Math.min(...xs), Math.max(...xs)];
    const [top, bottom] = [Math.min(...ys), Math.max(...ys)];
    if (left === right || top === bottom) return null;
    if (![left, right, top, bottom].every(side => Number.isInteger(side / size))) return null;

    const hasCorner = (x, y) => points.some(point => point.X === x && point.Y === y);
    if (![left, right].every(x => hasCorner(x, top) && hasCorner(x, bottom))) return null;

    const cells = [];
    for (let row = top / size; row < bottom / size; row++) {
        for (let column = left / size; column < right / size; column++) {
            cells.push([column, row]);
        }
    }
    return cells;
}

// A number from 0 to 99 that looks random but is the same for a cell every time,
// so that a room looks the same to every player and after every redraw
function cellNumber(column, row) {
    const mixed = Math.imul(column * 73856093 ^ row * 19349663, 0x5bd1e995);
    return ((mixed ^ mixed >>> 15) >>> 0) % 100;
}

// The tiles of a theme that show blocks, as {column, row, frame}, given the cells
// of every block: one per cell, and decorations in some of the free cells above
// and below them. None goes in the cells of taken, as [column, row], where a jump
// pad, spikes or a crumbling platform are
export function tileCells(cells, theme, taken = []) {
    const key = (column, row) => `${column},${row}`;
    const filled = new Set(cells.map(([column, row]) => key(column, row)));
    const takenKeys = new Set(taken.map(([column, row]) => key(column, row)));
    const tiles = [];
    const decorations = [];
    cells.forEach(([column, row]) => {
        const number = cellNumber(column, row);
        if (filled.has(key(column, row - 1))) {
            const fill = number < 82 ? 'Fill0' : number < 93 ? 'Fill1' : 'Fill2';
            tiles.push({ column, row, frame: theme + fill });
        } else {
            tiles.push({ column, row, frame: theme + (number % 2 ? 'Top1' : 'Top0') });
            if (number < 16) decorations.push({ column, row: row - 1, frame: theme + (number < 8 ? 'Plant0' : 'Plant1') });
        }
        if (!filled.has(key(column, row + 1)) && number >= 80) {
            decorations.push({ column, row: row + 1, frame: `${theme}Hang` });
        }
    });
    return [...decorations.filter(({ column, row }) => !takenKeys.has(key(column, row))), ...tiles];
}

// The backdrop and the blocks, which rarely change, drawn once to an offscreen
// canvas in game coordinates and copied from there every frame
export class BlockLayer {
    constructor() {
        this.canvas = null;
        this.drawnKey = null;
        this.reset();
    }

    // Forgets the theme: the next room may have another
    reset() {
        this.theme = null;
    }

    // Sets the art to draw the room with, the default for a name this client does not know
    setTheme(name) {
        this.theme = Object.hasOwn(ROOM_THEMES, name ?? '') ? name : DEFAULT_THEME;
    }

    // A plain colour close to the backdrop
    get backdropColor() {
        return ROOM_THEMES[this.theme]?.backdropColor ?? Constants.BACKDROP_COLOR;
    }

    isBackdropLoaded() {
        return this.theme !== null && sprites.isLoaded(backdropSheet(this.theme));
    }

    // taken are the cells, as [column, row], of the room's jump pads, spikes and crumbling
    // platforms, which are drawn over this layer and keep its decorations out
    render(canvasCtx, blocks, width, height, taken = []) {
        // What the canvas shows. Not the block objects or IDs: a full update
        // replaces every block's state, usually with the same points.
        const key = JSON.stringify([
            width, height, this.theme, sprites.isLoaded('tiles'), this.isBackdropLoaded(),
            blocks.map(block => block.serverState.pts), taken,
        ]);
        if (key !== this.drawnKey) {
            this.redraw(blocks, width, height, taken);
            this.drawnKey = key;
        }

        canvasCtx.imageSmoothingEnabled = false;
        canvasCtx.drawImage(this.canvas, 0, 0, width, height);
    }

    redraw(blocks, width, height, taken = []) {
        this.canvas ??= document.createElement('canvas');
        this.canvas.width = width;
        this.canvas.height = height;
        const ctx = this.canvas.getContext('2d');

        ctx.fillStyle = this.backdropColor;
        ctx.fillRect(0, 0, width, height);
        if (this.isBackdropLoaded()) {
            ctx.imageSmoothingEnabled = false;
            ctx.drawImage(sprites.images[backdropSheet(this.theme)], 0, 0, width, height);
        }

        const cells = [];
        blocks.forEach(block => {
            const blockCells = sprites.isLoaded('tiles') ? gridCells(block.serverState.pts) : null;
            if (blockCells) {
                cells.push(...blockCells);
            } else {
                block.drawFlat(ctx);
            }
        });
        tileCells(cells, this.theme ?? DEFAULT_THEME, taken).forEach(({ column, row, frame }) => {
            sprites.draw(ctx, frame, column * Constants.BLOCK_CELL_PX, row * Constants.BLOCK_CELL_PX);
        });
    }
}

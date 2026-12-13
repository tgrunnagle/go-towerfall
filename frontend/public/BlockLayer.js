import { Constants } from './Constants.js';
import { sprites } from './Sprites.js';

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

// The tile for each cell, as {column, row, frame}, given the cells of every
// block: grass on top where no block has the cell above
export function tileCells(cells) {
    const key = (column, row) => `${column},${row}`;
    const filled = new Set(cells.map(([column, row]) => key(column, row)));
    return cells.map(([column, row]) => ({
        column,
        row,
        frame: filled.has(key(column, row - 1)) ? 'stone' : 'stoneGrass',
    }));
}

// The backdrop and the blocks, which rarely change, drawn once to an offscreen
// canvas in game coordinates and copied from there every frame
export class BlockLayer {
    constructor() {
        this.canvas = null;
        this.drawnKey = null;
    }

    render(canvasCtx, blocks, width, height) {
        // What the canvas shows. Not the block objects or IDs: a full update
        // replaces every block's state, usually with the same points.
        const key = JSON.stringify([width, height, sprites.isLoaded('tiles'), blocks.map(block => block.serverState.pts)]);
        if (key !== this.drawnKey) {
            this.redraw(blocks, width, height);
            this.drawnKey = key;
        }

        canvasCtx.imageSmoothingEnabled = false;
        canvasCtx.drawImage(this.canvas, 0, 0, width, height);
    }

    redraw(blocks, width, height) {
        this.canvas ??= document.createElement('canvas');
        this.canvas.width = width;
        this.canvas.height = height;
        const ctx = this.canvas.getContext('2d');

        ctx.fillStyle = Constants.BACKDROP_COLOR;
        ctx.fillRect(0, 0, width, height);

        const cells = [];
        blocks.forEach(block => {
            const blockCells = sprites.isLoaded('tiles') ? gridCells(block.serverState.pts) : null;
            if (blockCells) {
                cells.push(...blockCells);
            } else {
                block.drawFlat(ctx);
            }
        });
        tileCells(cells).forEach(({ column, row, frame }) => {
            sprites.draw(ctx, frame, column * Constants.BLOCK_CELL_PX, row * Constants.BLOCK_CELL_PX);
        });
    }
}

import { tileCells } from './BlockLayer.js';
import { Constants } from './Constants.js';
import { DEFAULT_THEME, ROOM_THEMES } from './RoomThemes.js';
import { backdropSheet, sprites } from './Sprites.js';

// The colour of a block drawn without its tiles, as in the arena
const PLAIN_BLOCK_COLOR = '#009900';

// The block cells of a map's layout, as [column, row]: a row of cells per
// string, 'B' for a block
export function layoutCells(layout) {
    return layout.flatMap((row, rowIndex) => [...row].flatMap(
        (cell, column) => cell === 'B' ? [[column, rowIndex]] : []));
}

// The arguments each canvas was last asked to draw, so that a sheet that loads
// late does not draw a map over the one picked after it
const latest = new WeakMap();

// Draws a whole room of a map, given its theme and layout (as GET /api/maps
// sends them), at the size the game draws it: the backdrop and the blocks in
// plain colours until the sheets are loaded, then their art
export function drawMapPreview(canvas, { theme, layout }) {
    const name = Object.hasOwn(ROOM_THEMES, theme ?? '') ? theme : DEFAULT_THEME;
    const rows = layout ?? [];
    const size = Constants.BLOCK_CELL_PX;
    const cells = layoutCells(rows);
    const request = { name, rows };
    latest.set(canvas, request);

    const draw = () => {
        if (latest.get(canvas) !== request) return;
        // Setting the size clears what was drawn
        canvas.width = Math.max(1, ...rows.map(row => row.length)) * size;
        canvas.height = Math.max(1, rows.length) * size;
        const ctx = canvas.getContext('2d');
        ctx.imageSmoothingEnabled = false;

        ctx.fillStyle = ROOM_THEMES[name].backdropColor;
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        if (sprites.isLoaded(backdropSheet(name))) {
            ctx.drawImage(sprites.images[backdropSheet(name)], 0, 0, canvas.width, canvas.height);
        }

        if (sprites.isLoaded('tiles')) {
            tileCells(cells, name).forEach(({ column, row, frame }) => {
                sprites.draw(ctx, frame, column * size, row * size);
            });
        } else {
            ctx.fillStyle = PLAIN_BLOCK_COLOR;
            cells.forEach(([column, row]) => ctx.fillRect(column * size, row * size, size, size));
        }
    };

    draw();
    // Each sheet on its own, so that one that fails to load does not hold back the other
    [backdropSheet(name), 'tiles'].filter(sheet => !sprites.isLoaded(sheet)).forEach(sheet => {
        sprites.whenLoaded(sheet).then(draw);
    });
}

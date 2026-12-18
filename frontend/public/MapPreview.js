import { tileCells } from './BlockLayer.js';
import { Constants } from './Constants.js';
import { DEFAULT_THEME, ROOM_THEMES } from './RoomThemes.js';
import { backdropSheet, sprites } from './Sprites.js';
import { CrumbleGameObject } from './game_objects/CrumbleGameObject.js';

// The colour of a block drawn without its tiles, as in the arena
const PLAIN_BLOCK_COLOR = '#009900';

// The cells of a map's layout with a character, as [column, row]: a row of cells per string
const cellsOf = (layout, char) => layout.flatMap((row, rowIndex) => [...row].flatMap(
    (cell, column) => cell === char ? [[column, rowIndex]] : []));

// The block cells of a map's layout, as [column, row]: a row of cells per
// string, 'B' for a block
export function layoutCells(layout) {
    return cellsOf(layout, 'B');
}

// The jump pads ('J') and spikes ('S') of a map's layout, as {column, row, tile}, where tile is
// their name in TILES of Sprites.js. Any character other than these and 'B' is open space
export function layoutTiles(layout) {
    return [['J', 'JumpPad'], ['S', 'Spikes']].flatMap(([char, tile]) =>
        cellsOf(layout, char).map(([column, row]) => ({ column, row, tile })));
}

// The crumbling platforms of a map's layout, one per unbroken run of 'C' in a row, each as the
// state the server sends of it, in place and not set off
export function layoutCrumbles(layout) {
    const size = Constants.BLOCK_CELL_PX;
    return layout.flatMap((row, rowIndex) => [...row.matchAll(/C+/g)].map(({ index, 0: run }) => {
        const [left, right, top, bottom] = [index * size, (index + run.length) * size, rowIndex * size, (rowIndex + 1) * size];
        return {
            objectType: 'crumble', gone: false, goesMs: 0,
            pts: [{ X: left, Y: top }, { X: right, Y: top }, { X: right, Y: bottom }, { X: left, Y: bottom }],
        };
    }));
}

// Plain colours of the tiles, drawn without their art
const PLAIN_TILE_COLORS = { JumpPad: Constants.JUMP_PAD_PLAIN_COLOR, Spikes: Constants.SPIKES_PLAIN_COLOR };

// The arguments each canvas was last asked to draw, so that a sheet that loads
// late does not draw a map over the one picked after it
const latest = new WeakMap();

// Draws a whole room of a map, given its theme and layout (as GET /api/maps
// sends them), at the size the game draws it: the backdrop, the blocks, the jump
// pads, the spikes and the crumbling platforms in plain colours until the sheets
// are loaded, then their art
export function drawMapPreview(canvas, { theme, layout }) {
    const name = Object.hasOwn(ROOM_THEMES, theme ?? '') ? theme : DEFAULT_THEME;
    const rows = layout ?? [];
    const size = Constants.BLOCK_CELL_PX;
    const cells = layoutCells(rows);
    const tiles = layoutTiles(rows);
    const crumbles = layoutCrumbles(rows).map(state => new CrumbleGameObject(state));
    const taken = [...tiles.map(({ column, row }) => [column, row]), ...crumbles.flatMap(crumble => crumble.cells())];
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
            tileCells(cells, name, taken).forEach(({ column, row, frame }) => {
                sprites.draw(ctx, frame, column * size, row * size);
            });
            tiles.forEach(({ column, row, tile }) => sprites.draw(ctx, name + tile, column * size, row * size));
        } else {
            ctx.fillStyle = PLAIN_BLOCK_COLOR;
            cells.forEach(([column, row]) => ctx.fillRect(column * size, row * size, size, size));
            tiles.forEach(({ column, row, tile }) => {
                ctx.fillStyle = PLAIN_TILE_COLORS[tile];
                ctx.fillRect(column * size, row * size, size, size);
            });
        }
        crumbles.forEach(crumble => crumble.drawCrumble(ctx, 0, name));
    };

    draw();
    // Each sheet on its own, so that one that fails to load does not hold back the other
    [backdropSheet(name), 'tiles'].filter(sheet => !sprites.isLoaded(sheet)).forEach(sheet => {
        sprites.whenLoaded(sheet).then(draw);
    });
}

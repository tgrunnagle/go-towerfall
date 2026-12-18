import { itemKind } from './ItemKinds.js';
import { ART_SCALE, FRAMES, sprites } from './Sprites.js';

// The size of an icon's canvas each way: the tallest item fills it
export const ITEM_ICON_SIZE = 32;

// The radius of an item drawn without a sprite, as in the arena
const PLAIN_RADIUS = 12;

// Draws an item of a kind, as it lies in the arena, in the middle of a canvas: a
// plain shape until the sprites are loaded, or if the kind has no frame
export function drawItemIcon(canvas, kind) {
    canvas.width = ITEM_ICON_SIZE;
    canvas.height = ITEM_ICON_SIZE;
    const { itemFrame, drawPlain } = itemKind(kind);
    const canvasCtx = canvas.getContext('2d');
    const centre = ITEM_ICON_SIZE / 2;
    const drawSprite = () => {
        const { w, h } = FRAMES[itemFrame];
        // Setting the width clears what was drawn
        canvas.width = ITEM_ICON_SIZE;
        sprites.draw(canvasCtx, itemFrame, centre - w * ART_SCALE / 2, centre - h * ART_SCALE / 2);
    };

    if (itemFrame && sprites.isLoaded('items')) {
        drawSprite();
        return;
    }
    drawPlain(canvasCtx, centre, centre, PLAIN_RADIUS);
    if (itemFrame) sprites.whenLoaded('items').then(drawSprite);
}

// Draws the item of a kind centred at (x, y) within size each way: its sprite, or a plain
// shape until the sprites are loaded
export function drawItemAt(canvasCtx, kind, x, y, size) {
    const { itemFrame, drawPlain } = itemKind(kind);
    if (itemFrame && sprites.isLoaded('items')) {
        const { w, h } = FRAMES[itemFrame];
        sprites.draw(canvasCtx, itemFrame, x - w * ART_SCALE / 2, y - h * ART_SCALE / 2);
    } else {
        drawPlain(canvasCtx, x, y, size / 2);
    }
}

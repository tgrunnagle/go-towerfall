import { Constants } from './Constants.js';

// How each kind of item is drawn, by the kind the server sends:
//   itemFrame, itemCentreY   frame of the item in the arena, and the art pixel row of it
//                            that is at the item's place
//   iconFrame                frame of the icon over a player who holds the item
//   drawPlain                draws the item or the icon around (x, y) without a sprite:
//                            until they are loaded, or if the kind has no such frame
//   arrowFrame               frame of an arrow with the item's power, as long as the
//                            ordinary arrow
//   arrowPlainColor          colour of that arrow until the sprites are loaded
const ITEM_KINDS = {
    bomb: {
        itemFrame: 'bomb',
        itemCentreY: 10, // the middle of the bomb's body, below its fuse
        iconFrame: 'bombIcon',
        drawPlain: drawPlainBomb,
        arrowFrame: 'specialArrow',
        arrowPlainColor: Constants.SPECIAL_ARROW_PLAIN_COLOR,
    },
    swap: {
        itemFrame: 'swap',
        itemCentreY: 6.5, // the middle of the frame
        iconFrame: 'swapIcon',
        drawPlain: drawPlainSwap,
        arrowFrame: 'swapArrow',
        arrowPlainColor: Constants.SWAP_COLOR,
    },
};

// A kind that a newer server sends and this client does not know
const UNKNOWN_KIND = {
    drawPlain: drawPlainMarker,
    arrowFrame: 'specialArrow',
    arrowPlainColor: Constants.SPECIAL_ARROW_PLAIN_COLOR,
};

export const itemKind = (kind) => Object.hasOwn(ITEM_KINDS, kind) ? ITEM_KINDS[kind] : UNKNOWN_KIND;

// A disc with a fuse
function drawPlainBomb(canvasCtx, x, y, radius) {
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

// Two triangles that point opposite ways, one above the other
function drawPlainSwap(canvasCtx, x, y, radius) {
    [[1, Constants.SWAP_COLOR], [-1, Constants.SWAP_BACK_COLOR]].forEach(([side, color]) => {
        canvasCtx.beginPath();
        canvasCtx.moveTo(x - side * radius, y - side * radius);
        canvasCtx.lineTo(x + side * radius, y - side * radius / 2);
        canvasCtx.lineTo(x - side * radius, y);
        canvasCtx.closePath();
        canvasCtx.fillStyle = color;
        canvasCtx.fill();
    });
}

// A disc with a rim
function drawPlainMarker(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.UNKNOWN_ITEM_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.UNKNOWN_ITEM_RIM_COLOR;
    canvasCtx.lineWidth = 2;
    canvasCtx.stroke();
}

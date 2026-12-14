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
    bouncy: {
        itemFrame: 'bouncy',
        itemCentreY: 6,
        iconFrame: 'bouncyIcon',
        drawPlain: drawPlainBall,
        arrowFrame: 'bouncyArrow',
        arrowPlainColor: Constants.BOUNCY_PLAIN_COLOR,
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

// A disc with a band across it
function drawPlainBall(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.BOUNCY_PLAIN_COLOR;
    canvasCtx.fill();
    canvasCtx.beginPath();
    canvasCtx.moveTo(x - radius, y);
    canvasCtx.lineTo(x + radius, y);
    canvasCtx.strokeStyle = Constants.BOUNCY_PLAIN_BAND_COLOR;
    canvasCtx.lineWidth = radius / 3;
    canvasCtx.stroke();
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

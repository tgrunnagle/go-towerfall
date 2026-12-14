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
//   drawOnLanded             for a kind that keeps its power in a landed arrow: draws what
//                            shows that, over the arrow, with and without sprites
const ITEM_KINDS = {
    bomb: {
        itemFrame: 'bomb',
        itemCentreY: 10, // the middle of the bomb's body, below its fuse
        iconFrame: 'bombIcon',
        drawPlain: drawPlainBomb,
        arrowFrame: 'specialArrow',
        arrowPlainColor: Constants.SPECIAL_ARROW_PLAIN_COLOR,
    },
    mine: {
        itemFrame: 'mine',
        itemCentreY: 5,
        iconFrame: 'mineIcon',
        drawPlain: drawPlainMine,
        arrowFrame: 'specialArrow',
        arrowPlainColor: Constants.SPECIAL_ARROW_PLAIN_COLOR,
        drawOnLanded: drawMineLight,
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

// The upper half of a disc on a striped base
function drawPlainMine(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius, Math.PI, Math.PI * 2);
    canvasCtx.fillStyle = Constants.MINE_PLAIN_COLOR;
    canvasCtx.fill();
    canvasCtx.fillStyle = Constants.MINE_PLAIN_STRIPE_COLOR;
    canvasCtx.fillRect(x - radius, y, radius * 2, radius / 3);
}

// The light of a mine at (x, y): steady until it is armed, and blinking from then on
function drawMineLight(canvasCtx, x, y, armed, timestamp) {
    const isOn = !armed || Math.floor(timestamp / Constants.MINE_BLINK_MS) % 2 === 0;
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, Constants.MINE_LIGHT_RADIUS_PX, 0, Math.PI * 2);
    canvasCtx.fillStyle = isOn ? Constants.MINE_LIGHT_COLOR : Constants.MINE_LIGHT_OFF_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.MINE_LIGHT_RIM_COLOR;
    canvasCtx.lineWidth = 2;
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

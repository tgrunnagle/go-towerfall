import { Constants } from './Constants.js';
import { ART_SCALE, FRAMES, sprites } from './Sprites.js';

// How each kind of item is drawn, by the kind the server sends:
//   itemFrame, itemCentreY   frame of the item in the arena, and the art pixel row of it
//                            that is at the item's place
//   iconFrame                frame of the icon over a player who holds the item
//   drawPlain                draws the item or the icon around (x, y) without a sprite:
//                            until they are loaded, or if the kind has no such frame
//   arrowFrame               frame of an arrow with the item's power, as long as the
//                            ordinary arrow
//   arrowPlainColor          colour of that arrow until the sprites are loaded
//   arrowAlpha               how opaque that arrow is, from 0 to 1: opaque if left out
//   drawOnLanded             for a kind that keeps its power in a landed arrow: draws what
//                            shows that, over the arrow at (x, y), from the arrow's server
//                            state, with and without sprites
//   drawEffect               draws a player item that acts on the player at (x, y), whose
//                            circle has the radius playerRadius, from the ms it still acts
//   effectSec, effectColor   for a player item with a time limit: how long it acts, and the
//                            colour of the bar that shows its holder the time left
//   wearerAlpha              for a player item: how opaque the body of a player is drawn while
//                            it acts on it, from 0 to 1: opaque if left out
//   effectName, roomTint     the name on the banner of a room item while it acts on everyone,
//                            and the colour laid over the backdrop meanwhile
// The icon and the arrow are for arrow items only, the effect for player items, and the
// name and the tint for room items.
const ITEM_KINDS = {
    bomb: {
        itemFrame: 'bomb',
        itemCentreY: 10, // the middle of the bomb's body, below its fuse
        iconFrame: 'bombIcon',
        drawPlain: drawPlainBomb,
        arrowFrame: 'specialArrow',
        arrowPlainColor: Constants.SPECIAL_ARROW_PLAIN_COLOR,
    },
    shield: {
        itemFrame: 'shield',
        itemCentreY: 7,
        drawPlain: drawPlainShield,
        drawEffect: drawShieldBubble,
    },
    swap: {
        itemFrame: 'swap',
        itemCentreY: 6.5, // the middle of the frame
        iconFrame: 'swapIcon',
        drawPlain: drawPlainSwap,
        arrowFrame: 'swapArrow',
        arrowPlainColor: Constants.SWAP_COLOR,
    },
    bouncy: {
        itemFrame: 'bouncy',
        itemCentreY: 6,
        iconFrame: 'bouncyIcon',
        drawPlain: drawPlainBall,
        arrowFrame: 'bouncyArrow',
        arrowPlainColor: Constants.BOUNCY_PLAIN_COLOR,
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
    split: {
        itemFrame: 'split',
        itemCentreY: 5.5, // the middle of the frame
        iconFrame: 'splitIcon',
        drawPlain: drawPlainSplit,
        arrowFrame: 'splitArrow',
        arrowPlainColor: Constants.SPLIT_PLAIN_COLOR,
    },
    ghost: {
        itemFrame: 'ghost',
        itemCentreY: 6,
        iconFrame: 'ghostIcon',
        drawPlain: drawPlainGhost,
        arrowFrame: 'ghostArrow',
        arrowPlainColor: Constants.GHOST_PLAIN_COLOR,
        // Half transparent for as long as it passes through blocks
        arrowAlpha: Constants.GHOST_ARROW_ALPHA,
    },
    blink: {
        itemFrame: 'blink',
        itemCentreY: 6,
        iconFrame: 'blinkIcon',
        drawPlain: drawPlainSpark,
        arrowFrame: 'blinkArrow',
        arrowPlainColor: Constants.BLINK_COLOR,
    },
    blackhole: {
        itemFrame: 'blackHole',
        itemCentreY: 6, // the middle of the frame
        iconFrame: 'blackHoleIcon',
        drawPlain: drawPlainBlackHole,
        arrowFrame: 'blackHoleArrow',
        arrowPlainColor: Constants.BLACK_HOLE_PLAIN_COLOR,
        drawOnLanded: drawBlackHole,
    },
    recall: {
        itemFrame: 'recall',
        itemCentreY: 6, // the middle of the frame
        iconFrame: 'recallIcon',
        drawPlain: drawPlainRecall,
        arrowFrame: 'recallArrow',
        arrowPlainColor: Constants.RECALL_COLOR,
        drawOnLanded: drawRecallMark,
    },
    boots: {
        itemFrame: 'boots',
        itemCentreY: 5.5, // the middle of the frame
        drawPlain: drawPlainBoot,
        drawEffect: drawBootWings,
        effectSec: Constants.BOOTS_TIME_SEC,
        effectColor: Constants.BOOTS_TIME_COLOR,
    },
    magnet: {
        itemFrame: 'magnet',
        itemCentreY: 6, // the middle of the frame
        drawPlain: drawPlainMagnet,
        drawEffect: drawMagnetArcs,
        effectSec: Constants.MAGNET_TIME_SEC,
        effectColor: Constants.MAGNET_COLOR,
    },
    cloak: {
        itemFrame: 'cloak',
        itemCentreY: 6, // the middle of the frame
        drawPlain: drawPlainCloak,
        wearerAlpha: Constants.CLOAK_WEARER_ALPHA,
        effectSec: Constants.CLOAK_TIME_SEC,
        effectColor: Constants.CLOAK_TIME_COLOR,
    },
    giant: {
        itemFrame: 'giant',
        itemCentreY: 6, // the middle of the frame
        drawPlain: drawPlainMushroom,
        // No drawEffect: a giant is drawn as big as its rad says
        effectSec: Constants.GIANT_TIME_SEC,
        effectColor: Constants.GIANT_COLOR,
    },
    hotpotato: {
        itemFrame: 'present',
        itemCentreY: 6, // the middle of the frame
        drawPlain: drawPlainPresent,
        drawEffect: drawHotPotato,
        effectSec: Constants.HOT_POTATO_TIME_SEC,
        effectColor: Constants.HOT_POTATO_GLOW_COLOR,
    },
    lowgravity: {
        itemFrame: 'lowGravity',
        itemCentreY: 5, // the middle of the moon
        drawPlain: drawPlainMoon,
        effectName: 'Low gravity',
        roomTint: Constants.LOW_GRAVITY_TINT_COLOR,
    },
};

// A kind that a newer server sends and this client does not know
const UNKNOWN_KIND = {
    drawPlain: drawPlainMarker,
    arrowFrame: 'specialArrow',
    arrowPlainColor: Constants.SPECIAL_ARROW_PLAIN_COLOR,
};

export const itemKind = (kind) => Object.hasOwn(ITEM_KINDS, kind) ? ITEM_KINDS[kind] : UNKNOWN_KIND;

// Draws a frame of the item sheet, which must be loaded, with its middle at (x, y)
function drawCentred(canvasCtx, name, x, y, scale = 1) {
    const { w, h } = FRAMES[name];
    sprites.draw(canvasCtx, name, x - w * ART_SCALE * scale / 2, y - h * ART_SCALE * scale / 2, { scale });
}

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
function drawMineLight(canvasCtx, x, y, { arm }, timestamp) {
    const isOn = !arm || Math.floor(timestamp / Constants.MINE_BLINK_MS) % 2 === 0;
    if (sprites.isLoaded('items')) {
        drawCentred(canvasCtx, isOn ? 'mineLight' : 'mineLightOff', x, y);
        return;
    }
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, Constants.MINE_LIGHT_RADIUS_PX, 0, Math.PI * 2);
    canvasCtx.fillStyle = isOn ? Constants.MINE_LIGHT_COLOR : Constants.MINE_LIGHT_OFF_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.MINE_LIGHT_RIM_COLOR;
    canvasCtx.lineWidth = 2;
    canvasCtx.stroke();
}

// A shield: flat at the top, with a point at the bottom
function drawPlainShield(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.moveTo(x - radius, y - radius);
    canvasCtx.lineTo(x + radius, y - radius);
    canvasCtx.lineTo(x + radius, y);
    canvasCtx.lineTo(x, y + radius);
    canvasCtx.lineTo(x - radius, y);
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.SHIELD_PLAIN_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.SHIELD_PLAIN_RIM_COLOR;
    canvasCtx.lineWidth = 2;
    canvasCtx.stroke();
}

// A bubble around the player
function drawShieldBubble(canvasCtx, x, y, playerRadius) {
    const radius = playerRadius + Constants.SHIELD_BUBBLE_OFFSET_PX;
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.SHIELD_BUBBLE_FILL_COLOR;
    canvasCtx.fill();
    if (sprites.isLoaded('items')) {
        // Drawn for a player of the normal size
        drawCentred(canvasCtx, 'shieldBubble', x, y, radius / (Constants.PLAYER_RADIUS_PX + Constants.SHIELD_BUBBLE_OFFSET_PX));
        return;
    }
    canvasCtx.strokeStyle = Constants.SHIELD_BUBBLE_COLOR;
    canvasCtx.lineWidth = Constants.SHIELD_BUBBLE_LINE_WIDTH;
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

// Three strokes that fan out upwards from one point
function drawPlainSplit(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    [-1, 0, 1].forEach((side) => {
        canvasCtx.moveTo(x, y + radius);
        canvasCtx.lineTo(x + side * radius, y - radius);
    });
    canvasCtx.strokeStyle = Constants.SPLIT_PLAIN_COLOR;
    canvasCtx.lineWidth = radius / 3;
    canvasCtx.stroke();
}

// A round head on a body with a ragged hem, and two eyes
function drawPlainGhost(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius, Math.PI, 0);
    canvasCtx.lineTo(x + radius, y + radius);
    canvasCtx.lineTo(x + radius / 2, y + radius / 2);
    canvasCtx.lineTo(x, y + radius);
    canvasCtx.lineTo(x - radius / 2, y + radius / 2);
    canvasCtx.lineTo(x - radius, y + radius);
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.GHOST_PLAIN_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.GHOST_PLAIN_RIM_COLOR;
    canvasCtx.lineWidth = 2;
    canvasCtx.stroke();
    [-1, 1].forEach((side) => {
        canvasCtx.beginPath();
        canvasCtx.arc(x + side * radius / 3, y, radius / 6, 0, Math.PI * 2);
        canvasCtx.fillStyle = Constants.GHOST_PLAIN_RIM_COLOR;
        canvasCtx.fill();
    });
}

// A moon: a pale disc with two craters
function drawPlainMoon(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.LOW_GRAVITY_PLAIN_COLOR;
    canvasCtx.fill();
    canvasCtx.fillStyle = Constants.LOW_GRAVITY_PLAIN_CRATER_COLOR;
    [[-0.35, -0.3, 0.3], [0.35, 0.3, 0.2]].forEach(([dx, dy, size]) => {
        canvasCtx.beginPath();
        canvasCtx.arc(x + dx * radius, y + dy * radius, size * radius, 0, Math.PI * 2);
        canvasCtx.fill();
    });
}

// A four-pointed spark
function drawPlainSpark(canvasCtx, x, y, radius) {
    const inner = radius / 3;
    canvasCtx.beginPath();
    canvasCtx.moveTo(x, y - radius);
    [[inner, -inner], [radius, 0], [inner, inner], [0, radius], [-inner, inner], [-radius, 0], [-inner, -inner]]
        .forEach(([dx, dy]) => canvasCtx.lineTo(x + dx, y + dy));
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.BLINK_COLOR;
    canvasCtx.fill();
}

// A black disc in a violet ring
function drawPlainBlackHole(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius * 0.75, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.BLACK_HOLE_CORE_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.BLACK_HOLE_PLAIN_COLOR;
    canvasCtx.lineWidth = radius / 3;
    canvasCtx.stroke();
}

// An open black hole at (x, y): a ring at the edge of its reach, the rch that the server
// sends, so that everyone sees exactly where it pulls, and a dark core with a swirl that turns
function drawBlackHole(canvasCtx, x, y, { rch }, timestamp) {
    if (!(rch > 0)) return;
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, rch, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.BLACK_HOLE_REACH_FILL_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.BLACK_HOLE_REACH_COLOR;
    canvasCtx.lineWidth = Constants.BLACK_HOLE_REACH_LINE_WIDTH;
    canvasCtx.stroke();

    const turns = (timestamp / 1000) * Constants.BLACK_HOLE_SWIRL_HZ;
    if (sprites.isLoaded('items')) {
        drawCentred(canvasCtx, `blackHoleCore${Math.floor(turns * 8) % 4}`, x, y);
        return;
    }
    const radius = Constants.BLACK_HOLE_CORE_RADIUS_PX;
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.BLACK_HOLE_CORE_COLOR;
    canvasCtx.fill();
    const turn = turns * Math.PI * 2;
    canvasCtx.strokeStyle = Constants.BLACK_HOLE_PLAIN_COLOR;
    canvasCtx.lineWidth = 3;
    [0, Math.PI].forEach((offset) => {
        canvasCtx.beginPath();
        canvasCtx.arc(x, y, radius, turn + offset, turn + offset + Math.PI * 0.6);
        canvasCtx.stroke();
    });
}

// A loop that runs back to where it started, with an arrowhead at its end
function drawPlainRecall(canvasCtx, x, y, radius) {
    const loop = radius * 0.7;
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, loop, -Math.PI / 2, Math.PI);
    canvasCtx.strokeStyle = Constants.RECALL_COLOR;
    canvasCtx.lineWidth = radius / 3;
    canvasCtx.stroke();
    canvasCtx.beginPath();
    canvasCtx.moveTo(x - loop, y - radius / 2);
    canvasCtx.lineTo(x - loop / 2, y + radius / 8);
    canvasCtx.lineTo(x - loop * 1.5, y + radius / 8);
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.RECALL_COLOR;
    canvasCtx.fill();
}

// The mark on a landed arrow that is about to fly back: nobody can pick it up
function drawRecallMark(canvasCtx, x, y) {
    if (sprites.isLoaded('items')) {
        drawCentred(canvasCtx, 'recallMark', x, y);
    } else {
        drawPlainRecall(canvasCtx, x, y, Constants.RECALL_MARK_RADIUS_PX);
    }
}

// A boot that points right, with a wing at its heel
function drawPlainBoot(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.moveTo(x - radius / 3, y - radius);
    [[radius / 2, -radius], [radius / 2, 0], [radius, radius / 2], [radius, radius], [-radius / 3, radius]]
        .forEach(([dx, dy]) => canvasCtx.lineTo(x + dx, y + dy));
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.BOOTS_PLAIN_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.BOOTS_RIM_COLOR;
    canvasCtx.lineWidth = 2;
    canvasCtx.stroke();
    drawWing(canvasCtx, x - radius / 3, y + radius / 3, -1, radius);
}

// A wing at each foot of a player
function drawBootWings(canvasCtx, x, y, playerRadius) {
    [-1, 1].forEach((side) => {
        const rootX = x + side * playerRadius * 0.45;
        const rootY = y + playerRadius * 0.8;
        if (sprites.isLoaded('items')) {
            // The root is in the lower corner of the frame that is nearer to the player
            const scale = playerRadius / Constants.PLAYER_RADIUS_PX;
            const { w, h } = FRAMES.bootWing;
            const left = side > 0 ? rootX : rootX - w * ART_SCALE * scale;
            sprites.draw(canvasCtx, 'bootWing', left, rootY - h * ART_SCALE * scale, { flip: side < 0, scale });
        } else {
            drawWing(canvasCtx, rootX, rootY, side, playerRadius * 0.7);
        }
    });
}

// A wing of two feathers from its root at (x, y) up and to the side, -1 for left and 1 for right
function drawWing(canvasCtx, x, y, side, size) {
    canvasCtx.beginPath();
    canvasCtx.moveTo(x, y);
    [[1, -0.9], [0.8, -0.35], [1, -0.25], [0.6, 0.15]]
        .forEach(([dx, dy]) => canvasCtx.lineTo(x + side * dx * size, y + dy * size));
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.BOOTS_WING_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.BOOTS_RIM_COLOR;
    canvasCtx.lineWidth = 1.5;
    canvasCtx.stroke();
}

// A horseshoe that opens upwards, with pale tips
function drawPlainMagnet(canvasCtx, x, y, radius) {
    const arm = radius * 0.65;
    canvasCtx.lineWidth = radius / 2;
    canvasCtx.beginPath();
    canvasCtx.moveTo(x - arm, y - radius / 2);
    canvasCtx.lineTo(x - arm, y + radius / 4);
    canvasCtx.arc(x, y + radius / 4, arm, Math.PI, 0, true);
    canvasCtx.lineTo(x + arm, y - radius / 2);
    canvasCtx.strokeStyle = Constants.MAGNET_COLOR;
    canvasCtx.stroke();
    canvasCtx.beginPath();
    [-arm, arm].forEach((side) => {
        canvasCtx.moveTo(x + side, y - radius);
        canvasCtx.lineTo(x + side, y - radius / 2);
    });
    canvasCtx.strokeStyle = Constants.MAGNET_POLE_COLOR;
    canvasCtx.stroke();
}

// From the middle of a player to the near edge of the magnetArcs frame, in art pixels
const MAGNET_ARCS_GAP = 16;

// Two arcs at each side of a player, one outside the other
function drawMagnetArcs(canvasCtx, x, y, playerRadius) {
    if (sprites.isLoaded('items')) {
        // Drawn for a player of the normal size, with the inner arc at the first offset
        const [offset] = Constants.MAGNET_ARC_OFFSETS_PX;
        const scale = (playerRadius + offset) / (Constants.PLAYER_RADIUS_PX + offset);
        const { w, h } = FRAMES.magnetArcs;
        const top = y - h * ART_SCALE * scale / 2;
        const gap = MAGNET_ARCS_GAP * ART_SCALE * scale;
        sprites.draw(canvasCtx, 'magnetArcs', x + gap, top, { scale });
        sprites.draw(canvasCtx, 'magnetArcs', x - gap - w * ART_SCALE * scale, top, { flip: true, scale });
        return;
    }
    canvasCtx.strokeStyle = Constants.MAGNET_COLOR;
    canvasCtx.lineWidth = Constants.MAGNET_ARC_LINE_WIDTH;
    [0, Math.PI].forEach((middle) => {
        Constants.MAGNET_ARC_OFFSETS_PX.forEach((offset) => {
            canvasCtx.beginPath();
            canvasCtx.arc(x, y, playerRadius + offset,
                middle - Constants.MAGNET_ARC_HALF_RAD, middle + Constants.MAGNET_ARC_HALF_RAD);
            canvasCtx.stroke();
        });
    });
}

// A cloak that nobody wears: a hood over a cape that widens to its hem
function drawPlainCloak(canvasCtx, x, y, radius) {
    canvasCtx.beginPath();
    canvasCtx.moveTo(x, y - radius);
    [[0.5, -0.6], [0.4, 0], [1, 1], [-1, 1], [-0.4, 0], [-0.5, -0.6]]
        .forEach(([dx, dy]) => canvasCtx.lineTo(x + dx * radius, y + dy * radius));
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.CLOAK_PLAIN_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.CLOAK_RIM_COLOR;
    canvasCtx.lineWidth = 2;
    canvasCtx.stroke();
}

// A mushroom: half a disc on a stem
function drawPlainMushroom(canvasCtx, x, y, radius) {
    canvasCtx.strokeStyle = Constants.GIANT_PLAIN_RIM_COLOR;
    canvasCtx.lineWidth = 2;
    canvasCtx.beginPath();
    canvasCtx.moveTo(x - radius / 3, y);
    [[radius / 3, 0], [radius / 3, radius], [-radius / 3, radius]]
        .forEach(([dx, dy]) => canvasCtx.lineTo(x + dx, y + dy));
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.GIANT_PLAIN_STEM_COLOR;
    canvasCtx.fill();
    canvasCtx.stroke();
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius, Math.PI, Math.PI * 2);
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.GIANT_COLOR;
    canvasCtx.fill();
    canvasCtx.stroke();
}

// A wrapped present: a box with a ribbon around it and a bow on top
function drawPlainPresent(canvasCtx, x, y, radius) {
    const top = y - radius / 2;
    canvasCtx.fillStyle = Constants.HOT_POTATO_PRESENT_COLOR;
    canvasCtx.fillRect(x - radius, top, radius * 2, radius * 1.5);
    canvasCtx.fillStyle = Constants.HOT_POTATO_RIBBON_COLOR;
    canvasCtx.fillRect(x - radius / 4, top, radius / 2, radius * 1.5);
    canvasCtx.beginPath();
    [-1, 1].forEach((side) => {
        canvasCtx.moveTo(x, top);
        canvasCtx.lineTo(x + side * radius * 0.7, y - radius);
        canvasCtx.lineTo(x + side * radius * 0.7, top);
        canvasCtx.closePath();
    });
    canvasCtx.fill();
}

// How many times the fuse of a hot potato has ticked once it has leftMs left. The fraction is how
// far it is towards its next tick. The ticks per second rise evenly while it burns
export function fuseTicks(leftMs) {
    const { HOT_POTATO_TIME_SEC: fuseSec, HOT_POTATO_FIRST_TICKS_PER_SEC: first, HOT_POTATO_LAST_TICKS_PER_SEC: last } = Constants;
    const burntSec = Math.min(Math.max(fuseSec - leftMs / 1000, 0), fuseSec);
    return first * burntSec + (last - first) * burntSec ** 2 / (2 * fuseSec);
}

// The hot potato in its holder's hands, which is dynamite with a watch on it, and a glow around the
// holder that grows stronger until the end
function drawHotPotato(canvasCtx, x, y, playerRadius, leftMs) {
    const burnt = 1 - Math.min(Math.max(leftMs / (Constants.HOT_POTATO_TIME_SEC * 1000), 0), 1);
    const { HOT_POTATO_GLOW_MIN_ALPHA: minAlpha, HOT_POTATO_GLOW_MAX_ALPHA: maxAlpha } = Constants;
    canvasCtx.save();
    canvasCtx.globalAlpha *= minAlpha + (maxAlpha - minAlpha) * burnt;
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, playerRadius + Constants.HOT_POTATO_GLOW_OFFSET_PX, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.HOT_POTATO_GLOW_COLOR;
    canvasCtx.fill();
    canvasCtx.restore();

    // As much bigger in the hands of a giant as the giant is
    const scale = playerRadius / Constants.PLAYER_RADIUS_PX;
    const middle = y + playerRadius * 0.4;
    if (sprites.isLoaded('items')) {
        drawCentred(canvasCtx, 'dynamite', x, middle, scale);
    } else {
        drawPlainDynamite(canvasCtx, x, middle, Constants.HOT_POTATO_RADIUS_PX * scale);
    }
}

// A red box with a watch on it
function drawPlainDynamite(canvasCtx, x, y, radius) {
    canvasCtx.fillStyle = Constants.HOT_POTATO_STICK_COLOR;
    canvasCtx.fillRect(x - radius, y - radius, radius * 2, radius * 2);
    canvasCtx.beginPath();
    canvasCtx.arc(x, y, radius * 0.6, 0, Math.PI * 2);
    canvasCtx.fillStyle = Constants.HOT_POTATO_FACE_COLOR;
    canvasCtx.fill();
    canvasCtx.strokeStyle = Constants.HOT_POTATO_RIM_COLOR;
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

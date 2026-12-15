import { Constants } from './Constants.js';
import { itemKind } from './ItemKinds.js';
import { ART_SCALE, FRAMES, sprites } from './Sprites.js';

// The effects of room items that act on everyone, such as the low gravity, from the
// roomEffects of the server's updates. Each update has them while they act, each kind with
// the sim time at which it ends. The client does not keep the sim clock, so it times each
// end from when the update arrived, off by network latency.
export class RoomEffects {
    constructor() {
        this.reset();
    }

    reset() {
        // kind -> performance.now() time, in ms, at which it ends
        this.ends = {};
        // seq of the update the ends came from
        this.seq = 0;
    }

    // Takes the effects of an update that is not older than the last one taken. An update
    // without them says that none acts.
    update({ roomEffects, simTimeMs, seq }) {
        if (seq < this.seq) return;
        this.seq = seq ?? this.seq;
        const now = performance.now();
        this.ends = {};
        if (simTimeMs == null) return;
        Object.entries(roomEffects ?? {}).forEach(([kind, endMs]) => {
            this.ends[kind] = now + endMs - simTimeMs;
        });
    }

    // The effects that still act at timestamp, each as {kind, secondsLeft}, in the order of
    // their kinds
    active(timestamp) {
        return Object.entries(this.ends)
            .filter(([, endMs]) => endMs > timestamp)
            .sort(([a], [b]) => a.localeCompare(b))
            .map(([kind, endMs]) => ({ kind, secondsLeft: Math.ceil((endMs - timestamp) / 1000) }));
    }

    // Lays the colour of each effect over the canvas, which shows the backdrop and the blocks
    drawTint(canvasCtx, timestamp, width, height) {
        this.active(timestamp).forEach(({ kind }) => {
            const { roomTint } = itemKind(kind);
            if (!roomTint) return;
            canvasCtx.fillStyle = roomTint;
            canvasCtx.fillRect(0, 0, width, height);
        });
    }

    // Draws a banner per effect, with the item, its name and the seconds left, in a row
    // centred at centerX, from top down
    drawBanners(canvasCtx, timestamp, centerX, top) {
        const banners = this.active(timestamp);
        if (banners.length === 0) return;

        const padding = Constants.ROOM_EFFECT_PADDING_PX;
        const gap = Constants.ROOM_EFFECT_GAP_PX;
        const height = Constants.ROOM_EFFECT_HEIGHT_PX;
        const iconSize = height - 2 * padding;
        canvasCtx.font = Constants.ROOM_EFFECT_FONT;
        const laidOut = banners.map(({ kind, secondsLeft }) => {
            const text = `${itemKind(kind).effectName ?? kind}  ${secondsLeft}`;
            return { kind, text, width: padding + iconSize + gap + canvasCtx.measureText(text).width + padding };
        });
        const total = laidOut.reduce((sum, { width }) => sum + width, 0) + gap * (laidOut.length - 1);

        let left = centerX - total / 2;
        canvasCtx.textAlign = 'left';
        canvasCtx.textBaseline = 'middle';
        laidOut.forEach(({ kind, text, width }) => {
            canvasCtx.fillStyle = Constants.ROOM_EFFECT_BG_COLOR;
            canvasCtx.fillRect(left, top, width, height);
            drawIcon(canvasCtx, kind, left + padding + iconSize / 2, top + height / 2, iconSize);
            canvasCtx.fillStyle = Constants.ROOM_EFFECT_TEXT_COLOR;
            canvasCtx.fillText(text, left + padding + iconSize + gap, top + height / 2);
            left += width + gap;
        });
    }
}

// Draws the item of a kind centred at (x, y) within size each way: its sprite, or a plain
// shape until the sprites are loaded
function drawIcon(canvasCtx, kind, x, y, size) {
    const { itemFrame, drawPlain } = itemKind(kind);
    if (itemFrame && sprites.isLoaded('items')) {
        const { w, h } = FRAMES[itemFrame];
        sprites.draw(canvasCtx, itemFrame, x - w * ART_SCALE / 2, y - h * ART_SCALE / 2);
    } else {
        drawPlain(canvasCtx, x, y, size / 2);
    }
}

import { Constants } from './Constants.js';
import { drawItemAt } from './ItemIcon.js';

// The keys that vote for the candidates, in their order
export const ITEM_VOTE_KEYS = ['1', '2', '3'];

// The vote of the dead players on the kind of the next item, from the itemVote of the server's
// match state. That has the candidates and the sim time at which the item is due. The client
// does not keep the sim clock, so it times the end from when the updates arrived, off by network
// latency.
export class ItemVote {
    constructor() {
        this.reset();
    }

    reset() {
        // The candidates, in the order of ITEM_VOTE_KEYS, or null without a vote
        this.kinds = null;
        // Sim time, in ms, at which the item of the vote is due
        this.simEndMs = null;
        // performance.now() time, in ms, of that end
        this.endMs = null;
        // The kind this client voted for, or null
        this.chosen = null;
    }

    // Takes the item vote of the newest match state, undefined without one, and the sim time at
    // which the server read it
    update(itemVote, simTimeMs) {
        if (!itemVote || simTimeMs == null) {
            this.reset();
            return;
        }
        const endMs = performance.now() + itemVote.endMs - simTimeMs;
        if (itemVote.endMs === this.simEndMs) {
            // An update that was held up on its way puts the end too late, so the earliest counts
            this.endMs = Math.min(this.endMs, endMs);
        } else {
            // The vote on another item, which starts without votes
            this.endMs = endMs;
            this.chosen = null;
        }
        this.simEndMs = itemVote.endMs;
        this.kinds = itemVote.kinds;
    }

    isOpen(timestamp) {
        return this.kinds != null && timestamp < this.endMs;
    }

    // The candidate at a place from 0, while the vote is open, or null
    kindAt(index, timestamp) {
        return this.isOpen(timestamp) ? this.kinds[index] ?? null : null;
    }

    // Remembers the kind this client voted for, to mark it
    choose(kind) {
        this.chosen = kind;
    }

    // Draws the candidates as a row of icons centred on centerX, with its bottom at bottom, and
    // the seconds left above it. With canVote each icon has the number of its key, and the one
    // chosen is marked
    draw(canvasCtx, timestamp, centerX, bottom, { canVote }) {
        if (!this.isOpen(timestamp)) return;

        const size = Constants.ITEM_VOTE_SLOT_PX;
        const gap = Constants.ITEM_VOTE_GAP_PX;
        const width = this.kinds.length * size + (this.kinds.length - 1) * gap;
        const top = bottom - size;
        const left = centerX - width / 2;

        canvasCtx.save();
        canvasCtx.font = Constants.ITEM_VOTE_FONT;
        canvasCtx.textAlign = 'center';
        canvasCtx.textBaseline = 'bottom';
        canvasCtx.fillStyle = Constants.ITEM_VOTE_TEXT_COLOR;
        const secondsLeft = Math.ceil((this.endMs - timestamp) / 1000);
        canvasCtx.fillText(`${Constants.ITEM_VOTE_TITLE}  ${secondsLeft}`, centerX, top - gap);

        this.kinds.forEach((kind, i) => {
            const x = left + i * (size + gap);
            canvasCtx.fillStyle = Constants.ITEM_VOTE_BG_COLOR;
            canvasCtx.fillRect(x, top, size, size);
            if (canVote && kind === this.chosen) {
                canvasCtx.lineWidth = Constants.ITEM_VOTE_CHOSEN_LINE_WIDTH;
                canvasCtx.strokeStyle = Constants.ITEM_VOTE_CHOSEN_COLOR;
                canvasCtx.strokeRect(x, top, size, size);
            }
            drawItemAt(canvasCtx, kind, x + size / 2, top + size / 2, Constants.ITEM_VOTE_ICON_PX);
            if (canVote) {
                canvasCtx.textAlign = 'left';
                canvasCtx.textBaseline = 'top';
                canvasCtx.fillStyle = Constants.ITEM_VOTE_TEXT_COLOR;
                canvasCtx.fillText(ITEM_VOTE_KEYS[i], x + Constants.ITEM_VOTE_KEY_INSET_PX, top + Constants.ITEM_VOTE_KEY_INSET_PX);
            }
        });
        canvasCtx.restore();
    }
}

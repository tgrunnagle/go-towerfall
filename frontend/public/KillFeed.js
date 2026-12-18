import { Constants } from './Constants.js';
import { shortenName } from './PlayerName.js';

const UNKNOWN_PLAYER = { name: '?', color: Constants.KILL_FEED_TEXT_COLOR };
// What stands in place of the killer for a death in the lava, and for one in spikes
export const LAVA_KILLER = { name: 'Lava', color: Constants.LAVA_COLOR };
export const SPIKES_KILLER = { name: 'Spikes', color: Constants.SPIKES_COLOR };
const ARROW = { name: ' \u2192 ', color: Constants.KILL_FEED_TEXT_COLOR };
const SPACE = { name: ' ', color: Constants.KILL_FEED_TEXT_COLOR };

// The last few kills, newest first. A line keeps the names and colours from the
// time of the kill, so a player who leaves later stays named.
export class KillFeed {
    constructor() {
        this.reset();
    }

    reset() {
        this.lines = [];
    }

    // Adds a line. killer and victim are {name, color}, or null if unknown. killer can be
    // LAVA_KILLER or SPIKES_KILLER. call is what the line calls out at its end, such as REVENGE of KillCalls.js,
    // or null.
    add(killer, victim, call = null) {
        const [from, to] = [killer, victim].map(player =>
            player?.name ? { name: shortenName(player.name), color: player.color } : UNKNOWN_PLAYER);
        const parts = [from, ARROW, to];
        if (call) parts.push(SPACE, { name: call, color: Constants.KILL_FEED_CALL_COLOR });
        this.lines.unshift({ startMs: performance.now(), parts });
        this.lines.length = Math.min(this.lines.length, Constants.KILL_FEED_MAX_LINES);
    }

    // Draws the lines down from top, each ending at right
    render(canvasCtx, timestamp, right, top) {
        this.lines = this.lines.filter(({ startMs }) => timestamp - startMs < Constants.KILL_FEED_TIME_MS);

        const padding = Constants.KILL_FEED_PADDING_PX;
        const height = Constants.KILL_FEED_LINE_HEIGHT_PX;
        canvasCtx.font = Constants.KILL_FEED_FONT;
        canvasCtx.textAlign = 'left';
        canvasCtx.textBaseline = 'middle';
        this.lines.forEach(({ parts }, index) => {
            const widths = parts.map(({ name }) => canvasCtx.measureText(name).width);
            const width = widths.reduce((sum, partWidth) => sum + partWidth, 0) + 2 * padding;
            const y = top + index * (height + Constants.KILL_FEED_LINE_GAP_PX);
            canvasCtx.fillStyle = Constants.KILL_FEED_BG_COLOR;
            canvasCtx.fillRect(right - width, y, width, height);

            let x = right - width + padding;
            parts.forEach(({ name, color }, i) => {
                canvasCtx.fillStyle = color;
                canvasCtx.fillText(name, x, y + height / 2);
                x += widths[i];
            });
        });
    }
}

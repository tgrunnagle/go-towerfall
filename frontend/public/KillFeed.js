import { Constants } from './Constants.js';
import { shortenName } from './PlayerName.js';

const UNKNOWN_PLAYER = { name: '?', color: Constants.KILL_FEED_TEXT_COLOR };
const ARROW = { name: ' \u2192 ', color: Constants.KILL_FEED_TEXT_COLOR };
const SPACE = { name: ' ', color: Constants.KILL_FEED_TEXT_COLOR };

// What the line of a kill can call out
export const REVENGE = 'Revenge!';
export const DOUBLE_KILL = 'Double kill!';

// Works out the feats that the kill feed calls out, from the deaths this client has seen, so one
// who joined late sees fewer calls. Times are on the server's sim clock.
export class KillCalls {
    constructor() {
        this.forgetMatch();
    }

    // Forgets every kill, as when a new match starts
    forgetMatch() {
        // victim ID -> the ID of the player who killed it last, until it takes revenge
        this.lastKillerOf = new Map();
        this.forgetRound();
    }

    // Forgets when each player last killed, as when a round starts
    forgetRound() {
        // killer ID -> the time of its last kill
        this.lastKillMs = new Map();
    }

    // Records a death at timeMs and returns what its line calls out, or null. A death that gives
    // nobody a kill, such as a suicide, calls out nothing and changes nothing. A kill of the player
    // who killed the killer last is a revenge, which settles the score, and one at most
    // DOUBLE_KILL_MS after the killer's last kill is a double kill, which wins if it is both.
    call(killerId, victimId, timeMs) {
        if (!killerId || killerId === victimId) return null;
        const lastKillMs = this.lastKillMs.get(killerId);
        const isDoubleKill = lastKillMs !== undefined && timeMs - lastKillMs <= Constants.DOUBLE_KILL_MS;
        const isRevenge = this.lastKillerOf.get(killerId) === victimId;
        if (isRevenge) this.lastKillerOf.delete(killerId);
        this.lastKillerOf.set(victimId, killerId);
        this.lastKillMs.set(killerId, timeMs);
        if (isDoubleKill) return DOUBLE_KILL;
        return isRevenge ? REVENGE : null;
    }
}

// The last few kills, newest first. A line keeps the names and colours from the
// time of the kill, so a player who leaves later stays named.
export class KillFeed {
    constructor() {
        this.reset();
    }

    reset() {
        this.lines = [];
    }

    // Adds a line. killer and victim are {name, color}, or null if unknown. call is what the line
    // calls out at its end, such as REVENGE, or null.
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

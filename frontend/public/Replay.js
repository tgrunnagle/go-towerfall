import { Constants } from './Constants.js';
import { isReducedMotion } from './KillEffects.js';
import { ART_SCALE } from './Sprites.js';

const PICTURE_INTERVAL_MS = 1000 / Constants.REPLAY_PICTURES_PER_SEC;
const PICTURES_MS = Constants.REPLAY_BEFORE_MS + Constants.REPLAY_AFTER_MS;
const MAX_PICTURES = Math.round(PICTURES_MS / PICTURE_INTERVAL_MS);

// Whether a player that died is on the side that won: the winner itself, or a member of the team
// that won
const isOfWinner = (match, playerId) => (match.winnerTeam
    ? match.scores?.some(score => score.playerId === playerId && score.team === match.winnerTeam)
    : playerId === match.winnerId);

// Whether the update that changed the match from one state to the next brings a winning kill:
// a death that ends a round with a winner, a player or a team. A side can also win because the
// others left, even if one of it dies at that moment.
export function isWinningKill(previous, next, events) {
    return previous?.phase === 'playing'
        && ['round_over', 'match_over'].includes(next.phase)
        && Boolean(next.winnerId || next.winnerTeam)
        && Boolean(events?.some(({ type, data }) => type === 'player_died' && !isOfWinner(next, data.objectID)));
}

// The last pictures of the world as this client drew it, and the replay of a winning kill,
// which shows them again in slow motion
export class Replay {
    constructor() {
        this.reset();
    }

    // Forgets every picture, and with them their canvases
    reset() {
        // Oldest first, each as {canvas, atMs}
        this.pictures = [];
        // Canvases without a picture, to draw the next ones on
        this.spareCanvases = [];
        // When the next picture is due
        this.dueMs = 0;
        // When the kill happened that is replayed, or will be. Null without a replay
        this.killMs = null;
        // When the first moment that the replay shows was
        this.fromMs = null;
    }

    // Starts the replay of a kill at nowMs, which begins a little later. None with reduced
    // motion or too few pictures.
    start(nowMs) {
        // A hidden page draws nothing, which leaves old pictures
        this.dropBefore(nowMs - PICTURES_MS);
        const recordedMs = this.pictures.length ? this.pictures.at(-1).atMs - this.pictures[0].atMs : 0;
        if (isReducedMotion() || recordedMs < Constants.REPLAY_MIN_MS) return;

        this.killMs = nowMs;
        // Shorter if the pictures start later, rather than a still picture first
        this.fromMs = Math.max(nowMs - Constants.REPLAY_BEFORE_MS, this.pictures[0].atMs);
    }

    end() {
        this.killMs = null;
        this.fromMs = null;
    }

    // The picture that the replay shows at timestamp, or null while there is no replay
    pictureAt(timestamp) {
        if (this.killMs === null) return null;

        const sinceStartMs = timestamp - this.killMs - Constants.REPLAY_DELAY_MS;
        if (sinceStartMs < 0) return null;

        const shownMs = this.fromMs + sinceStartMs * Constants.REPLAY_SPEED;
        if (shownMs >= this.killMs + Constants.REPLAY_AFTER_MS || isReducedMotion()) {
            this.end();
            return null;
        }
        return (this.pictures.findLast(({ atMs }) => atMs <= shownMs) ?? this.pictures[0]).canvas;
    }

    // Draws the replay in place of the world, and returns whether there is one at timestamp
    draw(canvasCtx, timestamp, width, height) {
        const picture = this.pictureAt(timestamp);
        if (!picture) return false;

        canvasCtx.imageSmoothingEnabled = false;
        canvasCtx.drawImage(picture, 0, 0, width, height);
        drawLabel(canvasCtx, width / 2, height - Constants.OVERLAY_MARGIN_PX);
        return true;
    }

    // Keeps what is on the canvas, which shows a room of width x height game pixels, unless
    // the last picture is too recent or a replay has all of its pictures
    keep(canvas, timestamp, width, height) {
        if (this.killMs !== null && timestamp > this.killMs + Constants.REPLAY_AFTER_MS) return;
        // A frame can be a little early for a display as fast as the pictures
        if (timestamp < this.dueMs - PICTURE_INTERVAL_MS / 4 || isReducedMotion()) return;
        // From when this one was due, so that a faster display gets no fewer pictures
        this.dueMs = Math.max(this.dueMs, timestamp - PICTURE_INTERVAL_MS) + PICTURE_INTERVAL_MS;

        this.dropBefore(timestamp - PICTURES_MS);
        if (this.pictures.length >= MAX_PICTURES) this.dropOldest();
        const picture = this.spareCanvases.pop() ?? createPicture(width / ART_SCALE, height / ART_SCALE);
        picture.getContext('2d').drawImage(canvas, 0, 0, picture.width, picture.height);
        this.pictures.push({ canvas: picture, atMs: timestamp });
    }

    dropBefore(timeMs) {
        while (this.pictures[0]?.atMs <= timeMs) this.dropOldest();
    }

    dropOldest() {
        this.spareCanvases.push(this.pictures.shift().canvas);
    }
}

function createPicture(width, height) {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    // One pixel of the art becomes one of the picture
    canvas.getContext('2d').imageSmoothingEnabled = false;
    return canvas;
}

// Draws the word that tells the replay from the game, centred at centerX and down to bottom
function drawLabel(canvasCtx, centerX, bottom) {
    const height = Constants.REPLAY_HEIGHT_PX;
    canvasCtx.font = Constants.REPLAY_FONT;
    const width = canvasCtx.measureText(Constants.REPLAY_LABEL).width + 2 * Constants.REPLAY_PADDING_PX;
    canvasCtx.fillStyle = Constants.REPLAY_BG_COLOR;
    canvasCtx.fillRect(centerX - width / 2, bottom - height, width, height);
    canvasCtx.fillStyle = Constants.REPLAY_TEXT_COLOR;
    canvasCtx.textAlign = 'center';
    canvasCtx.textBaseline = 'middle';
    canvasCtx.fillText(Constants.REPLAY_LABEL, centerX, bottom - height / 2);
}

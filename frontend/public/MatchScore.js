import { Constants } from './Constants.js';
import { playerColor } from './game_objects/PlayerGameObject.js';
import { shortenName } from './PlayerName.js';

// Whether the countdown of a round has started between two match states, each null without a
// match. Messages can be missed, so a new round counts also if the end of the last was not seen.
export function isRoundStart(previous, next) {
    return next?.phase === 'countdown'
        && !(previous?.phase === 'countdown' && previous.round === next.round);
}

// The line below the scores: what the game waits for, or how the round or match ended
function statusText({ phase, winnerName }) {
    const winner = shortenName(winnerName);
    switch (phase) {
        case 'waiting': return 'Waiting for a second player';
        case 'round_over': return winner ? `${winner} wins the round` : 'Draw';
        case 'match_over': return `${winner} wins the match`;
        default: return null;
    }
}

// Draws each player's name and wins down from top, centred at centerX, and the status
// below them. Returns where the box ends
export function drawMatchScore(canvasCtx, match, centerX, top) {
    const lines = match.scores.map(({ playerId, name, wins }) =>
        ({ text: `${shortenName(name)}  ${wins}`, color: playerColor(playerId) }));
    const status = statusText(match);
    if (status) lines.push({ text: status, color: Constants.MATCH_STATUS_COLOR });

    const padding = Constants.MATCH_SCORE_PADDING_PX;
    const lineHeight = Constants.MATCH_SCORE_LINE_HEIGHT_PX;
    canvasCtx.font = Constants.MATCH_SCORE_FONT;
    const width = Math.max(...lines.map(({ text }) => canvasCtx.measureText(text).width)) + 2 * padding;
    canvasCtx.fillStyle = Constants.MATCH_SCORE_BG_COLOR;
    const height = lines.length * lineHeight + 2 * padding;
    canvasCtx.fillRect(centerX - width / 2, top, width, height);

    canvasCtx.textAlign = 'center';
    canvasCtx.textBaseline = 'middle';
    lines.forEach(({ text, color }, index) => {
        canvasCtx.fillStyle = color;
        canvasCtx.fillText(text, centerX, top + padding + (index + 0.5) * lineHeight);
    });
    return top + height;
}

import { Constants } from './Constants.js';
import { CROWN_HEIGHT_PX, CROWN_WIDTH_PX, drawCrown, matchLeader } from './Crown.js';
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

// The title of each kind of award that the server gives at the end of a match (awardCounts in
// backend/pkg/server/match.go). A kind that is not here is not shown
export const AWARD_TITLES = {
    catches: 'Best catcher',
    stomps: 'Head stomper',
    shots: 'Trigger-happy',
    dashes: 'Always dashing',
    self_kills: 'Own worst enemy',
};

// One line per award of the match, in the order the server sends them, in the colour of the
// player that got it
const awardLines = (awards = []) => awards
    .filter(({ kind }) => Object.hasOwn(AWARD_TITLES, kind))
    .map(({ kind, playerId, name, count }) =>
        ({ text: `${AWARD_TITLES[kind]}  ${shortenName(name)}  ${count}`, color: playerColor(playerId) }));

// Draws each player's name and wins down from top, centred at centerX, with a crown to the left of
// the leader's, then the status and the awards of the match below them. Returns where the box ends
export function drawMatchScore(canvasCtx, match, centerX, top) {
    const leaderId = matchLeader(match);
    const lines = match.scores.map(({ playerId, name, wins }) =>
        ({ text: `${shortenName(name)}  ${wins}`, color: playerColor(playerId), isLeader: playerId === leaderId }));
    const status = statusText(match);
    if (status) lines.push({ text: status, color: Constants.MATCH_STATUS_COLOR });
    lines.push(...awardLines(match.awards));

    const padding = Constants.MATCH_SCORE_PADDING_PX;
    const lineHeight = Constants.MATCH_SCORE_LINE_HEIGHT_PX;
    // As much room at the right of a line as the crown takes at its left, so the text stays centred
    const crownRoom = CROWN_WIDTH_PX + Constants.CROWN_GAP_PX;
    canvasCtx.font = Constants.MATCH_SCORE_FONT;
    const textWidths = lines.map(({ text }) => canvasCtx.measureText(text).width);
    const width = Math.max(...lines.map(({ isLeader }, index) => textWidths[index] + (isLeader ? 2 * crownRoom : 0)))
        + 2 * padding;
    canvasCtx.fillStyle = Constants.MATCH_SCORE_BG_COLOR;
    const height = lines.length * lineHeight + 2 * padding;
    canvasCtx.fillRect(centerX - width / 2, top, width, height);

    canvasCtx.textAlign = 'center';
    canvasCtx.textBaseline = 'middle';
    lines.forEach(({ text, color, isLeader }, index) => {
        const middle = top + padding + (index + 0.5) * lineHeight;
        if (isLeader) {
            drawCrown(canvasCtx, centerX - textWidths[index] / 2 - crownRoom, middle - CROWN_HEIGHT_PX / 2);
        }
        canvasCtx.fillStyle = color;
        canvasCtx.fillText(text, centerX, middle);
    });
    return top + height;
}

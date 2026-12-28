import { Constants } from './Constants.js';
import { CROWN_HEIGHT_PX, CROWN_WIDTH_PX, drawCrown, matchLeader, sideOf } from './Crown.js';
import { sideColor, teamColor } from './game_objects/PlayerGameObject.js';
import { shortenName } from './PlayerName.js';

// Whether the countdown of a round has started between two match states, each null without a
// match. Messages can be missed, so a new round counts also if the end of the last was not seen.
export function isRoundStart(previous, next) {
    return next?.phase === 'countdown'
        && !(previous?.phase === 'countdown' && previous.round === next.round);
}

// The lines below the scores: what the game waits for, or how the round or match ended, and
// during a pause that the game master changes the settings. A team that won is named by its colour
function statusTexts({ phase, winnerName, winnerTeam }) {
    const winner = Constants.TEAM_NAMES[winnerTeam] ?? shortenName(winnerName);
    switch (phase) {
        case 'waiting': return ['Waiting for a second player'];
        case 'round_over': return [winner ? `${winner} wins the round` : 'Draw'];
        case 'match_over': return [`${winner} wins the match`];
        case 'paused':
            // A pause has no winner once the game master has changed the teams, as the scores
            // start again
            return winner
                ? [`${winner} wins the match`, Constants.PAUSED_STATUS]
                : [Constants.PAUSED_STATUS];
        default: return [];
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
// player that got it: with teams that of its team, unless it has left
const awardLines = (awards = [], scores = []) => awards
    .filter(({ kind }) => Object.hasOwn(AWARD_TITLES, kind))
    .map(({ kind, playerId, name, count }) => ({
        text: `${AWARD_TITLES[kind]}  ${shortenName(name)}  ${count}`,
        color: sideColor(playerId, scores.find(score => score.playerId === playerId)?.team),
    }));

// One line per player with its name and wins, in its colour. With teams one line per team instead,
// team 1 first, with the names of its players in the order they joined and the wins of the team,
// in its colour. A big team's names go on in the lines below, without the wins
function scoreLines(scores, leader) {
    if (!scores.some(({ team }) => team)) {
        return scores.map(score => ({
            text: `${shortenName(score.name)}  ${score.wins}`, color: sideColor(score.playerId), isLeader: sideOf(score) === leader,
        }));
    }
    const lines = [];
    for (const team of [1, 2]) {
        const members = scores.filter(score => score.team === team);
        if (members.length === 0) continue;
        const names = members.map(({ name }) => shortenName(name));
        const color = teamColor(team);
        for (let first = 0; first < names.length; first += Constants.TEAM_NAMES_PER_LINE) {
            const text = names.slice(first, first + Constants.TEAM_NAMES_PER_LINE).join(', ');
            lines.push(first === 0
                ? { text: `${text}  ${members[0].wins}`, color, isLeader: sideOf(members[0]) === leader }
                : { text, color });
        }
    }
    return lines;
}

// Draws each player's name and wins down from top, centred at centerX, or each team's names and
// wins, with a crown to the left of the leader's, then the status and the awards of the match below
// them, and last the team that the current player goes to at the next round, if nextTeam names one.
// Returns where the box ends
export function drawMatchScore(canvasCtx, match, centerX, top, nextTeam = null) {
    const lines = scoreLines(match.scores, matchLeader(match));
    lines.push(...statusTexts(match).map(text => ({ text, color: Constants.MATCH_STATUS_COLOR })));
    lines.push(...awardLines(match.awards, match.scores));
    if (nextTeam) lines.push({ text: `You join ${Constants.TEAM_NAMES[nextTeam]} next round`, color: teamColor(nextTeam) });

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

import { Constants } from './Constants.js';
import { ART_SCALE, FRAMES, sprites } from './Sprites.js';

// The size of the crown, in game pixels
export const CROWN_WIDTH_PX = FRAMES.crown.w * ART_SCALE;
export const CROWN_HEIGHT_PX = FRAMES.crown.h * ART_SCALE;

// The side of an entry of the score: its team in a match with teams, which has the wins of the
// team, and otherwise its player. The key is opaque: it is only compared with other sides
export const sideOf = ({ playerId, team }) => (team ? `team ${team}` : playerId);

// The leader of a match: the one side with the most wins, a player's ID or a team as sideOf names
// it. Nobody leads with a tie for the most wins, before anybody has won, or in free play, which
// has no match
export function matchLeader(match) {
    let leader = null;
    let most = 0;
    let isTied = false;
    const counted = new Set();
    for (const score of match?.scores ?? []) {
        const side = sideOf(score);
        // Each member of a team has the wins of the team
        if (counted.has(side)) continue;
        counted.add(side);
        if (score.wins > most) {
            [leader, most, isTied] = [side, score.wins, false];
        } else if (score.wins === most) {
            isTied = true;
        }
    }
    return isTied ? null : leader;
}

// The IDs of the players that wear the crown: the leader, or every player of the leading team
export function crownedIds(match) {
    const leader = matchLeader(match);
    return new Set((match?.scores ?? []).filter(score => sideOf(score) === leader).map(({ playerId }) => playerId));
}

// Draws the crown with its top left corner at (left, top): the sprite, or a plain gold crown
// with three points until its sheet loads
export function drawCrown(canvasCtx, left, top) {
    if (sprites.isLoaded('crown')) {
        sprites.draw(canvasCtx, 'crown', left, top);
        return;
    }
    const [w, h] = [CROWN_WIDTH_PX, CROWN_HEIGHT_PX];
    canvasCtx.save();
    canvasCtx.beginPath();
    canvasCtx.moveTo(left, top + h);
    canvasCtx.lineTo(left, top);
    canvasCtx.lineTo(left + w / 4, top + h / 2);
    canvasCtx.lineTo(left + w / 2, top);
    canvasCtx.lineTo(left + 3 * w / 4, top + h / 2);
    canvasCtx.lineTo(left + w, top);
    canvasCtx.lineTo(left + w, top + h);
    canvasCtx.closePath();
    canvasCtx.fillStyle = Constants.CROWN_PLAIN_COLOR;
    canvasCtx.fill();
    canvasCtx.lineWidth = 2;
    canvasCtx.strokeStyle = Constants.CROWN_OUTLINE_COLOR;
    canvasCtx.stroke();
    canvasCtx.restore();
}

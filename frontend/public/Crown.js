import { Constants } from './Constants.js';
import { ART_SCALE, FRAMES, sprites } from './Sprites.js';

// The size of the crown, in game pixels
export const CROWN_WIDTH_PX = FRAMES.crown.w * ART_SCALE;
export const CROWN_HEIGHT_PX = FRAMES.crown.h * ART_SCALE;

// The ID of the leader of a match: the one player with the most wins. Nobody leads with a tie
// for the most wins, before anybody has won, or in free play, which has no match
export function matchLeader(match) {
    let leaderId = null;
    let most = 0;
    let isTied = false;
    for (const { playerId, wins } of match?.scores ?? []) {
        if (wins > most) {
            [leaderId, most, isTied] = [playerId, wins, false];
        } else if (wins === most) {
            isTied = true;
        }
    }
    return isTied ? null : leaderId;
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

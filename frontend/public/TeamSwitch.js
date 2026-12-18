import { Constants } from './Constants.js';

// The key that switches the current player to the other team, in any case. On an Xbox controller
// View does (Gamepad.js)
export const TEAM_SWITCH_KEY = 'T';

// The phases in which a player may switch teams: outside the rounds (teamSwitchPhases in
// backend/pkg/server/match.go)
const TEAM_SWITCH_PHASES = ['waiting', 'countdown', 'round_over', 'match_over'];

// Whether the player with this ID may switch teams now, as the server decides it (switchTeam in
// backend/pkg/server/match.go): in a match with teams, outside the rounds, and unless it is the
// last of its team, which only matters once a match is on. False in free play and for a spectator
export function canSwitchTeam(match, playerId) {
    const own = match?.scores?.find(score => score.playerId === playerId);
    if (!own?.team || !TEAM_SWITCH_PHASES.includes(match.phase)) return false;
    return match.phase === 'waiting' || match.scores.filter(({ team }) => team === own.team).length > 1;
}

// Draws the hint that tells how to switch teams, centred at centerX with its bottom at bottom.
// Returns where its top is
export function drawTeamSwitchHint(canvasCtx, centerX, bottom) {
    return drawHint(canvasCtx, Constants.TEAM_SWITCH_HINT, centerX, bottom);
}

// Draws a hint of one line in a box, centred at centerX with its bottom at bottom. Returns where
// its top is
export function drawHint(canvasCtx, text, centerX, bottom) {
    canvasCtx.save();
    canvasCtx.font = Constants.TEAM_SWITCH_HINT_FONT;
    const padding = Constants.MATCH_SCORE_PADDING_PX;
    const width = canvasCtx.measureText(text).width + 2 * padding;
    const height = Constants.MATCH_SCORE_LINE_HEIGHT_PX + 2 * padding;
    canvasCtx.fillStyle = Constants.MATCH_SCORE_BG_COLOR;
    canvasCtx.fillRect(centerX - width / 2, bottom - height, width, height);
    canvasCtx.fillStyle = Constants.MATCH_STATUS_COLOR;
    canvasCtx.textAlign = 'center';
    canvasCtx.textBaseline = 'middle';
    canvasCtx.fillText(text, centerX, bottom - height / 2);
    canvasCtx.restore();
    return bottom - height;
}

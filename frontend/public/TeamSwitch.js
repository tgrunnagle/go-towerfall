import { Constants } from './Constants.js';
import { drawHint } from './Hint.js';

// The key that switches the current player to the other team, in any case. On an Xbox controller
// View does (Gamepad.js)
export const TEAM_SWITCH_KEY = 'T';

// The phases in which a player may switch teams: outside the rounds, the pause included
// (teamSwitchPhases in backend/pkg/server/match.go)
const TEAM_SWITCH_PHASES = ['waiting', 'countdown', 'round_over', 'match_over', 'paused'];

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

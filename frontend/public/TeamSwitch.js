import { Constants } from './Constants.js';
import { drawHint } from './Hint.js';

// The key that switches the current player to the other team, in any case. On an Xbox controller
// View does (Gamepad.js)
export const TEAM_SWITCH_KEY = 'T';

// The score of the player with this ID in a match with teams, or undefined: in free play, without
// teams and for a spectator
const teamScoreOf = (match, playerId) => match?.scores?.find(score => score.playerId === playerId && score.team);

// The team the player of a score is on in the next round
const nextRoundTeam = ({ team, nextTeam }) => nextTeam ?? team;

// Whether the player with this ID may switch teams, as the server decides it (setTeamLocked in
// backend/pkg/server/match.go): in a match with teams, and unless it is the last of its team in the
// next round, which only matters once a match is on. During a round the switch waits for the next
// one, and a second switch takes it back
export function canSwitchTeam(match, playerId) {
    const own = teamScoreOf(match, playerId);
    if (!own) return false;
    return match.phase === 'waiting'
        || match.scores.filter(score => nextRoundTeam(score) === nextRoundTeam(own)).length > 1;
}

// The team the player with this ID goes to at the next round, or null if it stays on its team
export const queuedTeam = (match, playerId) => teamScoreOf(match, playerId)?.nextTeam ?? null;

// The hint that tells what T does now for a player that may switch
export function teamSwitchHint(match, playerId) {
    if (queuedTeam(match, playerId)) return Constants.TEAM_STAY_HINT;
    return match.phase === 'playing' ? Constants.TEAM_SWITCH_NEXT_ROUND_HINT : Constants.TEAM_SWITCH_HINT;
}

// Draws the hint of teamSwitchHint, centred at centerX with its bottom at bottom. Returns where its
// top is
export function drawTeamSwitchHint(canvasCtx, match, playerId, centerX, bottom) {
    return drawHint(canvasCtx, teamSwitchHint(match, playerId), centerX, bottom);
}

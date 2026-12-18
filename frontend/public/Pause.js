import { Constants } from './Constants.js';
import { drawHint } from './TeamSwitch.js';

// The key with which the game master pauses at the end of a match to change the settings, and
// resumes, in any case
export const PAUSE_KEY = 'O';

// What the pause key does now: 'pause' for the game master at the end of a match, 'resume' for it
// during the pause (handlePauseMatch and handleResumeMatch in backend/pkg/server/settings_handlers.go),
// and null otherwise, as for anybody else and in free play
export function pauseKeyAction(match, isGameMaster) {
    if (!isGameMaster) return null;
    switch (match?.phase) {
        case 'match_over': return 'pause';
        case 'paused': return 'resume';
        default: return null;
    }
}

// Whether the hint that O pauses is shown: to the game master at the end of a match
export const showsPauseHint = (match, isGameMaster) => pauseKeyAction(match, isGameMaster) === 'pause';

// Draws the hint that O pauses, centred at centerX with its bottom at bottom. Returns where its top is
export function drawPauseHint(canvasCtx, centerX, bottom) {
    return drawHint(canvasCtx, Constants.PAUSE_HINT, centerX, bottom);
}

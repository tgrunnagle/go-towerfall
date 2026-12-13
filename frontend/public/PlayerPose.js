import { wrapAngle } from './Aim.js';
import { Constants } from './Constants.js';

// What a player's sprite shows, worked out from its state. Sides are 1 for
// right and -1 for left.

// The next pose from the previous one (null before the first), the velocity in
// the player's state and the time. legs is 'idle', 'run', 'rise' or 'fall'.
//
// The state has no "on the ground" flag, and dy alone misleads: it flickers a
// little above 0 on a standing player and passes through 0 at the top of a jump.
// So a player takes off when |dy| gets large, and lands when a fall stops or dy
// stays small for longer than it does at the top of a jump.
export function nextPose(prev, { dx, dy }, nowMs) {
    const verticalSpeed = dy ?? 0;
    let airborne = prev?.airborne ?? null; // 'rise', 'fall' or null
    let calmSinceMs = null; // when dy became small while airborne

    if (Math.abs(verticalSpeed) > Constants.PLAYER_AIRBORNE_SPEED_PX_SEC) {
        airborne = verticalSpeed < 0 ? 'rise' : 'fall';
    } else if (airborne) {
        calmSinceMs = prev.calmSinceMs ?? nowMs;
        if (airborne === 'fall' || nowMs - calmSinceMs >= Constants.PLAYER_LANDED_AFTER_MS) {
            airborne = null;
            calmSinceMs = null;
        }
    }

    return { legs: airborne ?? (dx ? 'run' : 'idle'), airborne, calmSinceMs };
}

// The name of the legs frame for a pose
export function legsFrame(legs, nowMs) {
    switch (legs) {
        case 'run':
            return `legsRun${Math.floor(nowMs / Constants.PLAYER_RUN_FRAME_MS) % 4}`;
        case 'rise':
            return 'legsRise';
        case 'fall':
            return 'legsFall';
        default:
            return 'legsIdle';
    }
}

// The side the head, torso and bow face. Near vertical they keep their last side.
export function bodySide(prevSide, aim) {
    const cos = Math.cos(aim);
    return Math.abs(cos) > Constants.PLAYER_SIDE_MIN_COS ? Math.sign(cos) : prevSide;
}

// The aim turned to the nearest of the angles the bow is drawn at
export function snapAim(aim) {
    const step = 2 * Math.PI / Constants.PLAYER_BOW_ANGLES;
    return wrapAngle(Math.round(aim / step) * step);
}

// How far the bow string is drawn, from 0 (at rest) to 3 (full charge), given
// PlayerGameObject's shot indicator
export function bowPullStep(shotIndicator, nowMs) {
    if (shotIndicator?.phase !== 'charging') return 0;
    const chargedSec = Math.max(0, nowMs - shotIndicator.startMs) / 1000;
    return Math.min(3, Math.floor(3 * chargedSec / Constants.SHOT_FULL_CHARGE_SEC));
}

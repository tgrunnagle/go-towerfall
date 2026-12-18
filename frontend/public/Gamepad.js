import { Constants } from './Constants.js';

// Phases of a control. It starts as WAITING, which counts as released but has to be
// released before it can be pressed: so one that is held when the reading starts does nothing.
const WAITING = 'waiting';
const UP = 'up';
const DOWN = 'down';

const axis = (pad, index) => pad.axes[index] ?? 0;

// Both sticks are positive to the right and downwards, as the game's axes are
const stick = (level, pressAt, releaseBelow, does) => ({ level, pressAt, releaseBelow, ...does });
const button = (index, does) => ({
    isButton: true, level: (pad) => Number(pad.buttons[index]?.pressed ?? false), pressAt: 1, releaseBelow: 1, ...does,
});
const trigger = (index, does) => ({
    isButton: true,
    level: (pad) => pad.buttons[index]?.value ?? 0,
    pressAt: Constants.PAD_TRIGGER_PRESS,
    releaseBelow: Constants.PAD_TRIGGER_RELEASE,
    ...does,
});

// The controls of an Xbox controller, by their indices in the standard mapping
// (https://w3c.github.io/gamepad/#remapping), and what each one does
const CONTROLS = [
    stick((pad) => -axis(pad, 0), Constants.PAD_WALK_PRESS, Constants.PAD_WALK_RELEASE, { key: 'A' }),
    stick((pad) => axis(pad, 0), Constants.PAD_WALK_PRESS, Constants.PAD_WALK_RELEASE, { key: 'D' }),
    stick((pad) => -axis(pad, 1), Constants.PAD_VERTICAL_PRESS, Constants.PAD_VERTICAL_RELEASE, { key: 'W' }),
    stick((pad) => axis(pad, 1), Constants.PAD_VERTICAL_PRESS, Constants.PAD_VERTICAL_RELEASE, { key: 'S' }),
    stick((pad) => Math.hypot(axis(pad, 2), axis(pad, 3)), Constants.PAD_AIM_PRESS, Constants.PAD_AIM_PRESS, { aims: true }),
    button(0, { key: 'W' }), // A
    button(1, { catches: true }), // B
    button(2, { key: 'SPACE' }), // X
    button(3), // Y
    button(4, { key: 'SPACE' }), // LB
    button(5), // RB
    trigger(6, { catches: true }), // LT
    trigger(7, { draws: true }), // RT
    button(8, { switchesTeam: true }), // View
    button(9), // Menu
    button(10), // left stick, pressed
    button(11), // right stick, pressed
    // While the player is dead, left, up and right vote for the candidates of the item vote
    button(12, { key: 'W', vote: 1 }), // D-pad up
    button(13, { key: 'S' }), // D-pad down
    button(14, { key: 'A', vote: 0 }), // D-pad left
    button(15, { key: 'D', vote: 2 }), // D-pad right
    button(16), // Xbox button
];

// The order in which keys pressed at once are sent, so that a dash goes last and
// sees the direction
const KEY_ORDER = ['A', 'D', 'S', 'W', 'SPACE'];

// The first connected controller with the standard mapping, or null. Browsers report
// none before a button on it is pressed, and reading them can be forbidden.
export function findPad() {
    try {
        const pads = Array.from(navigator.getGamepads?.() ?? []);
        return pads.find(pad => pad?.connected && pad.mapping === 'standard') ?? null;
    } catch {
        return null;
    }
}

const nextPhase = ({ pressAt, releaseBelow }, level, phase) => {
    if (level < releaseBelow) return UP;
    return phase === UP && level >= pressAt ? DOWN : phase;
};

// What a controller does now. previous is the result for the last frame, or null when
// the reading starts. With votes the D-pad buttons that vote do that instead of holding keys.
export function readPad(pad, previous = null, { votes = false } = {}) {
    const phases = CONTROLS.map((control, i) => nextPhase(control, control.level(pad), previous?.phases[i] ?? WAITING));
    const isVote = (control) => votes && control.vote != null;
    const held = CONTROLS.filter((control, i) => phases[i] === DOWN && !isVote(control));
    const pressed = CONTROLS.filter((_, i) => phases[i] === DOWN && previous?.phases[i] !== DOWN);

    return {
        index: pad.index,
        phases,
        // The keys held, by the names sent to the server
        keys: KEY_ORDER.filter(key => held.some(control => control.key === key)),
        isDrawing: held.some(control => control.draws),
        // The angle of the right stick in radians, 0 to the right and positive down, or
        // null while it is let go
        aimAngle: held.some(control => control.aims) ? Math.atan2(axis(pad, 3), axis(pad, 2)) : null,
        // Pressed since the last frame
        isCatchPressed: pressed.some(control => control.catches),
        isButtonPressed: pressed.some(control => control.isButton),
        // The place from 0 of the candidate a D-pad button pressed since the last frame votes
        // for, or null
        votePressed: pressed.find(isVote)?.vote ?? null,
        // Whether the button that switches teams was pressed since the last frame
        isTeamSwitchPressed: pressed.some(control => control.switchesTeam),
    };
}

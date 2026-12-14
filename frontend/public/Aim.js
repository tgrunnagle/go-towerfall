import { Constants } from './Constants.js';

// Wraps an angle in radians into [-π, π], in constant time for any finite angle
export function wrapAngle(angle) {
    return Math.atan2(Math.sin(angle), Math.cos(angle));
}

// Decides whether to send the current player's aim to the server this frame.
// aimState is GameStateManager.getAimState()'s result, lastSentMs the time of
// the last send, null before the first. Comparing with the server's aim, rather
// than sending on mouse moves, restores the aim after the server resets it on
// a respawn. Given lastSentAim, it also sends when the aim differs from that,
// since the server's last state can be older than the last send.
export function shouldSendAim(aimState, { socketOpen, nowMs, lastSentMs, lastSentAim = null }) {
    if (!aimState || !aimState.alive || !socketOpen) return false;
    if (lastSentMs != null && nowMs - lastSentMs < Constants.AIM_SEND_INTERVAL_MS) return false;
    const differsFrom = (aim) => Math.abs(wrapAngle(aimState.aim - aim)) > Constants.AIM_SEND_TOLERANCE_RAD;
    return differsFrom(aimState.serverAim) || (lastSentAim != null && differsFrom(lastSentAim));
}

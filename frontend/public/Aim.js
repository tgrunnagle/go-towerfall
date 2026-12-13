// Wraps an angle in radians into [-π, π], in constant time for any finite angle
export function wrapAngle(angle) {
    return Math.atan2(Math.sin(angle), Math.cos(angle));
}

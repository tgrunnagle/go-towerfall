import assert from 'node:assert/strict';
import { test } from 'node:test';

import { PlayerGameObject } from '../public/game_objects/PlayerGameObject.js';

// Server times in ms. A shot started at SHOT_START breaks after 0.8 s of charge
// and 1 s of over-charge, which sets a cooldown of 1 s.
const SHOT_START = 10_000;
const BREAK_COOLDOWN_END = SHOT_START + 2800;

// The player's state while it holds a shot, and after the shot ended
const held = { sht: true, shts: SHOT_START, shcd: 5000, ac: 3 };
const cases = [
    { name: 'over-held shot', next: { shcd: BREAK_COOLDOWN_END, ac: 3 }, isBreak: true },
    { name: 'over-held shot, seen a tick late', next: { shcd: BREAK_COOLDOWN_END + 20, ac: 3 }, isBreak: true },
    { name: 'over-held shot with an unknown start', prev: { shts: undefined }, next: { shcd: BREAK_COOLDOWN_END, ac: 3 }, isBreak: true },
    { name: 'released shot, which fires an arrow', next: { shcd: SHOT_START + 1500, ac: 2 }, isBreak: false },
    { name: 'shot released late in the over-charge', next: { shcd: BREAK_COOLDOWN_END, ac: 2 }, isBreak: false },
    { name: 'cancelled shot, which leaves the cooldown alone', next: { shcd: 5000, ac: 3 }, isBreak: false },
    { name: 'no cooldown in the state', next: { ac: 3 }, isBreak: false },
    // A reset moves the cooldown to the reset time and refills the arrows
    { name: 'room reset', next: { shcd: SHOT_START + 1500, ac: 4 }, isBreak: false },
    { name: 'room reset just before the break', next: { shcd: SHOT_START + 1799, ac: 4 }, isBreak: false },
    { name: 'room reset with full arrows', prev: { ac: 4 }, next: { shcd: SHOT_START + 1500, ac: 4 }, isBreak: false },
];

for (const { name, prev, next, isBreak } of cases) {
    test(`isShotBreak: ${name}: ${isBreak}`, () => {
        assert.equal(PlayerGameObject.isShotBreak({ ...held, ...prev }, { sht: false, ...next }), isBreak);
    });
}

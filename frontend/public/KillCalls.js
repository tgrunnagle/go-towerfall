import { Constants } from './Constants.js';

// What the line of a kill can call out
export const REVENGE = 'Revenge!';
export const DOUBLE_KILL = 'Double kill!';

// Works out the feats that the kill feed calls out, from the deaths this client has seen, so one
// who joined late sees fewer calls. Times are on the server's sim clock.
export class KillCalls {
    constructor() {
        this.forgetMatch();
    }

    // Forgets every kill, as when a new match starts
    forgetMatch() {
        // victim ID -> the ID of the player who killed it last, until it takes revenge
        this.lastKillerOf = new Map();
        this.forgetRound();
    }

    // Forgets when each player last killed, as when a round starts
    forgetRound() {
        // killer ID -> the time of its last kill
        this.lastKillMs = new Map();
    }

    // Records a death at timeMs and returns what its line calls out, or null. A death that gives
    // nobody a kill, such as a suicide, calls out nothing and changes nothing. A kill of the player
    // who killed the killer last is a revenge, which settles the score, and one at most
    // DOUBLE_KILL_MS after the killer's last kill is a double kill, which wins if it is both.
    call(killerId, victimId, timeMs) {
        if (!killerId || killerId === victimId) return null;
        const lastKillMs = this.lastKillMs.get(killerId);
        const isDoubleKill = lastKillMs !== undefined && timeMs - lastKillMs <= Constants.DOUBLE_KILL_MS;
        const isRevenge = this.lastKillerOf.get(killerId) === victimId;
        if (isRevenge) this.lastKillerOf.delete(killerId);
        this.lastKillerOf.set(victimId, killerId);
        this.lastKillMs.set(killerId, timeMs);
        if (isDoubleKill) return DOUBLE_KILL;
        return isRevenge ? REVENGE : null;
    }
}

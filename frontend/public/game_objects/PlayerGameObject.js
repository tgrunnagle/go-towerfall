import { GameObjectWithPosition } from "./GameObject.js";
import { fuseTicks, itemKind } from "../ItemKinds.js";
import { Constants } from "../Constants.js";
import { CROWN_HEIGHT_PX, CROWN_WIDTH_PX, drawCrown } from "../Crown.js";
import { bodySide, bowPullStep, bowShake, legsFrame, nextPose, snapAim } from "../PlayerPose.js";
import { ART_SCALE, CATCH_CUES, FRAMES, SHOT_CUES, sprites } from "../Sprites.js";

// Art pixel column of the bow frames that sits on the player's position
const BOW_PIVOT_X = 3;

// Above a player are its name, then its arrow icons, then the current player's
// marker, then the leader's crown. These are the distances from the top of the
// player's circle up to the top of the icons and of the marker, leaving a small gap
// between each.
const ARROW_ICONS_OFFSET_PX = 32;
const MARKER_OFFSET_PX = 46;

// Radius of the icon of a held item where it is drawn without a sprite
const PLAIN_ITEM_ICON_RADIUS_PX = 4;

const colorOfHue = (hue, saturationPct) => `hsl(${hue}, ${saturationPct}%, ${Constants.PLAYER_COLOR_LIGHTNESS_PCT}%)`;

// The colour of the player with this ID. Players differ only in hue.
export function playerColor(id, saturationPct = Constants.PLAYER_COLOR_SATURATION_PCT) {
    // Simple hash function to choose a hue from the player ID
    let hash = 0;
    for (let i = 0; i < id.length; i++) {
        hash = id.charCodeAt(i) + ((hash << 5) - hash) | 0;
    }

    return colorOfHue(Math.abs(hash) % 360, saturationPct);
}

// The colour of a team, 1 or 2, which all of its players have
export const teamColor = (team, saturationPct = Constants.PLAYER_COLOR_SATURATION_PCT) =>
    colorOfHue(Constants.TEAM_HUES[team], saturationPct);

// The colour of a player with this ID and team: that of its team in a match with teams, where the
// server gives it one, and otherwise its own
export const sideColor = (id, team, saturationPct = Constants.PLAYER_COLOR_SATURATION_PCT) =>
    (Constants.TEAM_HUES[team] === undefined ? playerColor(id, saturationPct) : teamColor(team, saturationPct));

export class PlayerGameObject extends GameObjectWithPosition {
    constructor(serverState, clientState) {
        super(serverState, clientState);
        this.getPlayerColor = this.getPlayerColor.bind(this);
        this.render = this.render.bind(this);
        this.dead = false;
        // The shot in progress, which the bow's pull and the cues at its tip show:
        // null, { phase: 'broken', startMs } or { phase: 'charging', startMs,
        // isFullChargeTaken } (see takeFullCharge()), timed with performance.now().
        // The first state seen only sets a baseline, so a player seen mid-charge
        // shows nothing until its next transition.
        this.shotIndicator = null;
        // When the cooldown of the last shot or break ends, timed like the shot, as
        // { endMs, isReadyTaken } (see takeShotReady()), or null
        this.shotCooldown = null;
        // The catch in progress, which the cues around the player show: null,
        // { phase: 'open', startMs, ccd, isSoundTaken } or { phase: 'missed', startMs,
        // endMs, ccd, isSoundTaken, isReadyTaken } (see takeCatchSounds()), timed and
        // started like the shot. ccd is the one the press set.
        this.catchIndicator = null;
        // When the cooldown of the last dash ends, timed like the shot, as
        // { endMs, isReadyTaken } (see takeDashReady()), or null. Only heard
        this.dashCooldown = null;
        // What the sprite shows, carried from frame to frame (see PlayerPose.js)
        this.pose = null;
        this.bodySide = 1;
        // Figures drawn during the last dash, oldest first, as { figure, atMs }
        this.dashTrail = [];
        // When the last shimmer of a player that a cloak hides from this client was first
        // seen, with performance.now()
        this.shimmerStartMs = null;
        // The last tick taken of the fuse of the hot potato it holds (see takeFuseTick())
        this.fuseTick = null;
        this.updateShimmer({}, this.serverState);
    }

    setServerState(state, key = null) {
        if (!key) {
            this.updateShotIndicator(this.serverState, state || {});
            this.updateCatchIndicator(this.serverState, state || {});
            this.updateDashCooldown(this.serverState, state || {});
            this.updateShimmer(this.serverState, state || {});
            if (state?.dead) {
                // A full update gives a dead player the speed of a fall since its
                // death, though it stays in place: drawn so, it would leave the screen
                state = { ...state, dx: 0, dy: 0 };
                this.dashTrail = [];
            }
        }
        super.setServerState(state, key);
    }

    // Whether a cloak hides the player from this client. The server then sends the place of
    // the player's last shimmer, and nothing of what it does. The player itself and spectators
    // get the true state, with the cloak only among the effects.
    isHidden() {
        return this.serverState.clk === true;
    }

    // The place of a hidden player has a new time (llut) with each shimmer, also when the
    // player stands still
    updateShimmer(prev, next) {
        if (!next.clk) return;
        if (!prev.clk || next.llut !== prev.llut) this.shimmerStartMs = performance.now();
        // Nothing drawn before it hid belongs to where it shows up again
        this.pose = null;
        this.dashTrail = [];
    }

    // The indicator does not use the server's sim clock (simTimeMs): it times itself from when
    // the client sees each transition, off by network latency.
    updateShotIndicator(prev, next) {
        const wasShooting = prev.sht === true;
        const isShooting = next.sht === true;

        const now = performance.now();
        if (next.dead || next.clk || prev.clk) {
            // Out of a cloak, the player may have drawn for any time
            this.shotIndicator = null;
            this.shotCooldown = null;
        } else if (!wasShooting && isShooting) {
            this.shotIndicator = { phase: 'charging', startMs: now, isFullChargeTaken: false };
            this.shotCooldown = null;
        } else if (wasShooting && !isShooting) {
            const isBreak = PlayerGameObject.isShotBreak(prev, next);
            this.shotIndicator = isBreak ? { phase: 'broken', startMs: now } : null;
            // A cancel has no cooldown
            const cooldownSec = isBreak ? Constants.SHOT_BREAK_COOLDOWN_SEC
                : (next.ac ?? 0) < (prev.ac ?? 0) ? Constants.SHOT_COOLDOWN_SEC : null;
            this.shotCooldown = cooldownSec === null ? null : { endMs: now + cooldownSec * 1000, isReadyTaken: false };
        }
    }

    // A press sets ccd to the end of a cooldown, and a catch sets it back to the
    // time of the catch. So a window that closes with the ccd it opened with was a
    // miss, and a later ccd than that is the press of another window.
    updateCatchIndicator(prev, next) {
        const indicator = this.catchIndicator;
        const now = performance.now();

        if (next.dead || next.clk || prev.clk) {
            this.catchIndicator = null;
        } else if (next.cth) {
            if (!prev.cth || (indicator && next.ccd > indicator.ccd)) {
                this.catchIndicator = { phase: 'open', startMs: now, ccd: next.ccd, isSoundTaken: false };
            }
        } else if (indicator && next.ccd !== indicator.ccd) {
            this.catchIndicator = null; // a catch, or a room reset
        } else if (indicator?.phase === 'open') {
            this.catchIndicator = {
                phase: 'missed',
                startMs: now,
                endMs: indicator.startMs + Constants.CATCH_COOLDOWN_SEC * 1000,
                ccd: indicator.ccd,
                isSoundTaken: false,
                isReadyTaken: false,
            };
        }
    }

    // A dash sets dcd to the end of its cooldown as it starts. A room reset moves dcd too,
    // but to the reset time, with no dash
    updateDashCooldown(prev, next) {
        if (next.dead || next.clk || prev.clk) {
            this.dashCooldown = null;
        } else if (next.dsh && next.dcd !== prev.dcd) {
            this.dashCooldown = { endMs: performance.now() + Constants.DASH_COOLDOWN_SEC * 1000, isReadyTaken: false };
        }
    }

    // A break stops the shot with a new shot cooldown and no arrow fired. A
    // release fires an arrow (the count drops) and a cancel or a death leaves
    // shcd alone. A room reset (the server's PlayerGameObject.Reset) also ends
    // the shot and moves shcd, but only to the reset time, and refills the
    // arrows; a break sets shcd at least full charge plus the over-charge
    // allowance plus the cooldown after the shot started. shts and shcd are
    // both server times, so comparing them is safe.
    static isShotBreak(prev, next) {
        if (next.shcd == null || next.shcd === prev.shcd) return false;
        if ((next.ac ?? 0) < (prev.ac ?? 0)) return false;
        if (prev.shts == null) return true;
        const minBreakCooldownEndMs = (Constants.SHOT_FULL_CHARGE_SEC
            + Constants.SHOT_OVERCHARGE_BREAK_SEC
            + Constants.SHOT_BREAK_COOLDOWN_SEC) * 1000;
        return next.shcd - prev.shts >= minBreakCooldownEndMs;
    }

    changeSounds(prev, next) {
        // What a cloak hid is not heard either, but the shot that ends it is
        if (prev.clk || next.clk) return !next.clk && !next.dead && next.ac < prev.ac ? ['shot'] : [];

        const sounds = [];
        if (prev.sht && !next.sht) {
            if (next.ac < prev.ac) {
                sounds.push('shot');
            } else if (!next.dead && PlayerGameObject.isShotBreak(prev, next)) {
                sounds.push('break');
            }
        }
        // A room reset refills the arrows too, but it also moves shcd
        if (!prev.dead && !next.dead && next.ac > prev.ac && next.shcd === prev.shcd) {
            sounds.push('pickup');
        }
        return sounds;
    }

    // Returns true once per charge, on the first call after it reaches full
    // charge. False if that call comes only after the break, as when the page
    // was hidden.
    takeFullCharge(timestamp) {
        const indicator = this.shotIndicator;
        if (indicator?.phase !== 'charging' || indicator.isFullChargeTaken) return false;

        const elapsedSec = (timestamp - indicator.startMs) / 1000;
        if (elapsedSec < Constants.SHOT_FULL_CHARGE_SEC) return false;
        indicator.isFullChargeTaken = true;
        return elapsedSec < Constants.SHOT_FULL_CHARGE_SEC + Constants.SHOT_OVERCHARGE_BREAK_SEC;
    }

    // Returns true once per cooldown of a shot or break, on the first call after it ends.
    // False if that call comes well after, as when the page was hidden.
    // Also false without an arrow to shoot, since the server ignores a press then; a pickup
    // has its own sound.
    takeShotReady(timestamp) {
        return PlayerGameObject.takeDue(this.shotCooldown, 'isReadyTaken', this.shotCooldown?.endMs, timestamp)
            && this.hasArrows();
    }

    // Likewise for the cooldown of a dash. A committed player cannot dash either (see
    // isCommitted()), so for one the cooldown's end moves along until it can move again
    takeDashReady(timestamp) {
        const cooldown = this.dashCooldown;
        if (cooldown && !cooldown.isReadyTaken && timestamp >= cooldown.endMs && this.isCommitted()) {
            cooldown.endMs = timestamp;
            return false;
        }
        return PlayerGameObject.takeDue(cooldown, 'isReadyTaken', cooldown?.endMs, timestamp);
    }

    hasArrows() {
        return (this.serverState.ac ?? 0) > 0;
    }

    // The names in SOUNDS of the catch's cues that are due and not yet heard: as the window
    // opens, as it closes without a catch, and as the cooldown after the miss ends
    takeCatchSounds(timestamp) {
        const indicator = this.catchIndicator;
        if (!indicator) return [];
        const sounds = [];
        if (PlayerGameObject.takeDue(indicator, 'isSoundTaken', indicator.startMs, timestamp)) {
            sounds.push(indicator.phase === 'open' ? 'catchOpen' : 'catchMiss');
        }
        if (indicator.phase === 'missed' && PlayerGameObject.takeDue(indicator, 'isReadyTaken', indicator.endMs, timestamp)) {
            sounds.push('catchReady');
        }
        return sounds;
    }

    // Marks the cue's flag once dueMs has come, and says whether that is soon enough after it
    // to be heard
    static takeDue(cue, flag, dueMs, timestamp) {
        if (!cue || cue[flag] || timestamp < dueMs) return false;
        cue[flag] = true;
        return timestamp - dueMs < Constants.CUE_SOUND_LATE_MS;
    }

    // Returns true once per tick of the fuse of the player's hot potato, also when it has just
    // got one. Several ticks between two calls, as when the page was hidden, count as one.
    takeFuseTick(timestamp) {
        const leftMs = this.effectLeftMs(this.serverState.fx?.hotpotato, timestamp);
        if (!(leftMs > 0)) {
            this.fuseTick = null;
            return false;
        }
        const tick = Math.floor(fuseTicks(leftMs));
        // An update that came faster than the last one can set the time left back a little
        if (this.fuseTick !== null && tick <= this.fuseTick) return false;
        this.fuseTick = tick;
        return true;
    }

    // A committed player used its last air move and cannot steer until it lands, kicks off a wall or loops through the room
    isCommitted() {
        const airMoves = this.serverState.fx?.boots ? Constants.BOOTS_AIR_MOVES : Constants.PLAYER_MAX_AIR_MOVES;
        return (this.serverState.jc ?? 0) >= airMoves;
    }

    // Utility functions
    getPlayerColor(saturationPct) {
        return sideColor(this.serverState.id ?? '', this.serverState.team, saturationPct);
    }

    // The player's colour, with most of it gone while the player is committed
    getBodyColor() {
        return this.isCommitted()
            ? this.getPlayerColor(Constants.PLAYER_COMMITTED_SATURATION_PCT)
            : this.getPlayerColor();
    }

    render(canvasCtx, timestamp) {
        if (this.serverState.dead) {
            return; // Don't render dead players
        }

        this.renderInternal(canvasCtx, timestamp);
    }

    renderInternal(canvasCtx, timestamp) {
        if (this.isHidden()) {
            this.drawShimmer(canvasCtx, timestamp);
            return;
        }

        // Interpolate object position and direction
        const { predictedX, predictedY } = this.interpPosition(timestamp);
        const dir = this.interpDirection();

        const playerRadius = this.serverState.rad || Constants.PLAYER_RADIUS_PX;
        // The body and the bow are in different sheets, so the archer needs both
        const hasSprites = sprites.isLoaded('player', 'items');

        canvasCtx.save();
        canvasCtx.globalAlpha = this.bodyAlpha();
        if (hasSprites) {
            this.drawArcher(canvasCtx, timestamp, predictedX, predictedY, playerRadius, dir);
        } else {
            this.drawPlainBody(canvasCtx, predictedX, predictedY, playerRadius);
        }

        // Drawn before the name and arrow count so they stay readable over it
        this.drawEffects(canvasCtx, timestamp, predictedX, predictedY, playerRadius);
        canvasCtx.restore();
        this.renderCatchCue(canvasCtx, timestamp, predictedX, predictedY, playerRadius);
        this.renderShotCue(canvasCtx, timestamp, predictedX, predictedY, playerRadius, dir);

        const { isCurrentPlayer } = this.clientState;
        if (hasSprites && isCurrentPlayer) {
            this.drawAimLine(canvasCtx, predictedX, predictedY, playerRadius, dir);
        }

        // Draw player name
        canvasCtx.fillStyle = '#000';
        canvasCtx.font = '16px VT323, Arial';
        canvasCtx.textAlign = 'center';
        // The spectator list and training overlay leave this at 'top', which
        // would put the name on the player's head
        canvasCtx.textBaseline = 'alphabetic';
        canvasCtx.fillText(this.serverState.name, predictedX, predictedY - playerRadius - 5);

        if (hasSprites) {
            this.drawArrowIcons(canvasCtx, predictedX, predictedY - playerRadius);
            if (isCurrentPlayer) {
                sprites.draw(canvasCtx, 'marker', predictedX - FRAMES.marker.w * ART_SCALE / 2,
                    predictedY - playerRadius - MARKER_OFFSET_PX);
            }
        } else {
            this.drawPlainDetails(canvasCtx, predictedX, predictedY, playerRadius, dir);
        }
        if (this.clientState.isLeader) {
            this.drawLeaderCrown(canvasCtx, predictedX, predictedY - playerRadius, isCurrentPlayer);
        }
        if (isCurrentPlayer) {
            this.drawEffectBars(canvasCtx, timestamp, predictedX, predictedY + playerRadius);
        }

        this.clientState.rendersSinceUpdate++;
    }

    // How opaque the body is, with the items that act on the player
    bodyAlpha() {
        return Math.min(1, ...Object.keys(this.serverState.fx ?? {}).map(kind => itemKind(kind).wearerAlpha ?? 1));
    }

    // Draws all that shows of a hidden player: the outline of its circle where it last
    // shimmered, which fades until the next one
    drawShimmer(canvasCtx, timestamp) {
        const elapsedMs = Math.max(0, (timestamp ?? performance.now()) - this.shimmerStartMs);
        if (elapsedMs >= Constants.CLOAK_SHIMMER_FADE_MS) return;

        const { x, y, rad } = this.serverState;
        canvasCtx.save();
        canvasCtx.globalAlpha = Constants.CLOAK_SHIMMER_ALPHA * (1 - elapsedMs / Constants.CLOAK_SHIMMER_FADE_MS);
        canvasCtx.beginPath();
        canvasCtx.arc(x, y, rad || Constants.PLAYER_RADIUS_PX, 0, Math.PI * 2);
        // The same path twice, so that it shows over light and dark
        canvasCtx.lineWidth = Constants.CLOAK_SHIMMER_LINE_WIDTH * 2;
        canvasCtx.strokeStyle = Constants.CLOAK_SHIMMER_RIM_COLOR;
        canvasCtx.stroke();
        canvasCtx.lineWidth = Constants.CLOAK_SHIMMER_LINE_WIDTH;
        canvasCtx.strokeStyle = Constants.CLOAK_SHIMMER_COLOR;
        canvasCtx.stroke();
        canvasCtx.restore();
    }

    // Legs show how the player moves; head, torso and bow show where it aims
    drawArcher(canvasCtx, timestamp, x, y, playerRadius, dir) {
        const now = timestamp ?? performance.now();
        this.pose = nextPose(this.pose, this.serverState, now);
        this.bodySide = bodySide(this.bodySide, dir);
        const legsSide = Math.sign(this.serverState.dx ?? 0) || this.bodySide;

        // A giant's sprites are as much bigger as it is
        const scale = playerRadius / Constants.PLAYER_RADIUS_PX;

        const figure = {
            x,
            y,
            scale,
            legs: legsFrame(this.pose.legs, now),
            flipLegs: legsSide < 0,
            flipBody: this.bodySide < 0,
            tint: this.getBodyColor(),
        };

        this.drawDashTrail(canvasCtx, now);
        this.drawFigure(canvasCtx, figure);
        this.recordDashTrail(figure, now);

        // The bow turns around the player's position, where arrows start. Mirrored
        // top to bottom on the left side, so that the arm stays below the arrow.
        canvasCtx.save();
        canvasCtx.translate(x, y);
        canvasCtx.rotate(snapAim(dir));
        canvasCtx.scale(scale, scale * this.bodySide);
        // A shot about to break shakes
        sprites.draw(canvasCtx, `bow${bowPullStep(this.shotIndicator, now)}`,
            -BOW_PIVOT_X * ART_SCALE, -FRAMES.bow0.h * ART_SCALE / 2 + bowShake(this.shotIndicator, now) * ART_SCALE);
        canvasCtx.restore();
    }

    // The archer without its bow
    drawFigure(canvasCtx, { x, y, scale, legs, flipLegs, flipBody, tint }) {
        const left = x - FRAMES.body.w * ART_SCALE * scale / 2;
        const top = y - FRAMES.body.h * ART_SCALE * scale / 2;
        sprites.draw(canvasCtx, legs, left, top, { flip: flipLegs, scale });
        sprites.draw(canvasCtx, 'bodyTint', left, top, { flip: flipBody, tint, scale });
        sprites.draw(canvasCtx, 'body', left, top, { flip: flipBody, scale });
    }

    // Draws the copies a dash left behind, each fading from when it was recorded
    drawDashTrail(canvasCtx, now) {
        this.dashTrail = this.dashTrail.filter(({ atMs }) => now - atMs < Constants.DASH_TRAIL_FADE_MS);
        this.dashTrail.forEach(({ figure, atMs }) => {
            canvasCtx.save();
            canvasCtx.globalAlpha = this.bodyAlpha() * Constants.DASH_TRAIL_ALPHA * (1 - (now - atMs) / Constants.DASH_TRAIL_FADE_MS);
            this.drawFigure(canvasCtx, figure);
            canvasCtx.restore();
        });
    }

    // Keeps the figure just drawn for the trail. Only positions the player was
    // drawn at are kept, so a move across the room's wrap line leaves none in between.
    recordDashTrail(figure, now) {
        if (!this.serverState.dsh || this.serverState.dead) return;
        const last = this.dashTrail.at(-1);
        if (last && now - last.atMs < Constants.DASH_TRAIL_INTERVAL_MS) return;
        this.dashTrail = [...this.dashTrail, { figure, atMs: now }].slice(-Constants.DASH_TRAIL_COPIES);
    }

    // Draws an icon for each arrow, and then one for the item it holds, in a centred row
    // above the name. playerTop is the top of the player's circle.
    drawArrowIcons(canvasCtx, x, playerTop) {
        const { ac, itm } = this.serverState;
        const arrowCount = ac || 0;
        const spacing = (FRAMES.arrowIcon.w + 1) * ART_SCALE;
        const iconCount = arrowCount + (itm ? 1 : 0);
        const left = x - (iconCount * spacing - ART_SCALE) / 2;
        for (let i = 0; i < arrowCount; i++) {
            sprites.draw(canvasCtx, 'arrowIcon', left + i * spacing, playerTop - ARROW_ICONS_OFFSET_PX);
        }
        if (!itm) return;
        const { iconFrame, drawPlain } = itemKind(itm);
        const itemLeft = left + arrowCount * spacing;
        const top = playerTop - ARROW_ICONS_OFFSET_PX;
        if (iconFrame) {
            sprites.draw(canvasCtx, iconFrame, itemLeft, top);
        } else {
            // In the middle of where the icon of a known kind is
            const { w, h } = FRAMES.arrowIcon;
            drawPlain(canvasCtx, itemLeft + w * ART_SCALE / 2, top + h * ART_SCALE / 2, PLAIN_ITEM_ICON_RADIUS_PX);
        }
    }

    // Draws the crown of the leader of the match above the arrow icons, or for the current player
    // above its marker. playerTop is the top of the player's circle.
    drawLeaderCrown(canvasCtx, x, playerTop, isCurrentPlayer) {
        const below = playerTop - (isCurrentPlayer ? MARKER_OFFSET_PX : ARROW_ICONS_OFFSET_PX);
        drawCrown(canvasCtx, x - CROWN_WIDTH_PX / 2, below - Constants.CROWN_GAP_PX - CROWN_HEIGHT_PX);
    }

    // Draws the player items that act on the player, such as a shield
    drawEffects(canvasCtx, timestamp, x, y, playerRadius) {
        Object.entries(this.serverState.fx ?? {}).forEach(([kind, endMs]) => {
            itemKind(kind).drawEffect?.(canvasCtx, x, y, playerRadius, this.effectLeftMs(endMs, timestamp));
        });
    }

    // The time until an item with a time limit, which ends at endMs, stops acting. The end is on
    // the server's sim clock, which has gone on since the last update
    effectLeftMs(endMs, timestamp) {
        const { simTimeMs, lastUpdateFromServer } = this.clientState;
        return endMs - simTimeMs - ((timestamp ?? performance.now()) - lastUpdateFromServer);
    }

    // Draws a bar for each item with a time limit that acts on the player, with the part of
    // its time that is left. playerBottom is the bottom of the player's circle.
    drawEffectBars(canvasCtx, timestamp, x, playerBottom) {
        const { EFFECT_BAR_WIDTH_PX: width, EFFECT_BAR_HEIGHT_PX: height } = Constants;
        const left = x - width / 2;
        let top = playerBottom + Constants.EFFECT_BAR_OFFSET_PX;
        Object.entries(this.serverState.fx ?? {}).forEach(([kind, endMs]) => {
            const { effectSec, effectColor } = itemKind(kind);
            if (!effectSec) return;
            const leftMs = this.effectLeftMs(endMs, timestamp);
            if (!(leftMs > 0)) return;
            canvasCtx.fillStyle = Constants.EFFECT_BAR_TRACK_COLOR;
            canvasCtx.fillRect(left - 1, top - 1, width + 2, height + 2);
            canvasCtx.fillStyle = effectColor;
            canvasCtx.fillRect(left, top, width * Math.min(leftMs / (effectSec * 1000), 1), height);
            top += height + Constants.EFFECT_BAR_GAP_PX;
        });
    }

    // Draws a dotted line from the bow at the exact aim, for the current player
    drawAimLine(canvasCtx, x, y, playerRadius, dir) {
        const dot = Constants.AIM_LINE_DOT_PX;
        // As far outside a giant's body as outside a normal one
        const outwards = playerRadius - Constants.PLAYER_RADIUS_PX;
        canvasCtx.save();
        canvasCtx.translate(x, y);
        canvasCtx.rotate(dir);
        canvasCtx.fillStyle = Constants.AIM_LINE_COLOR;
        for (let d = Constants.AIM_LINE_START_PX; d < Constants.AIM_LINE_END_PX; d += Constants.AIM_LINE_SPACING_PX) {
            canvasCtx.fillRect(d + outwards, -dot / 2, dot, dot);
        }
        canvasCtx.restore();
    }

    // The plain player, drawn until the sprites are loaded: the body here, and
    // everything over the shot cue in drawPlainDetails
    drawPlainBody(canvasCtx, x, y, playerRadius) {
        canvasCtx.beginPath();
        canvasCtx.arc(x, y, playerRadius, 0, Math.PI * 2);
        canvasCtx.fillStyle = this.getBodyColor();
        canvasCtx.fill();
    }

    drawPlainDetails(canvasCtx, x, y, playerRadius, dir) {
        // Draw arrow count
        const arrowCount = this.serverState.ac || 0;
        const arrowSpacing = 8;
        for (let i = 0; i < arrowCount; i++) {
            canvasCtx.beginPath();
            canvasCtx.moveTo(x - playerRadius + i * arrowSpacing, y - playerRadius - 15);
            canvasCtx.lineTo(x - playerRadius + i * arrowSpacing + 4, y - playerRadius - 20);
            canvasCtx.strokeStyle = '#000';
            canvasCtx.lineWidth = 2;
            canvasCtx.stroke();
        }
        const { itm } = this.serverState;
        if (itm) {
            itemKind(itm).drawPlain(canvasCtx, x - playerRadius + arrowCount * arrowSpacing + 4, y - playerRadius - 17, PLAIN_ITEM_ICON_RADIUS_PX);
        }

        // Draw velocity indicator
        if (this.serverState.dx !== 0 || this.serverState.dy !== 0) {
            canvasCtx.beginPath();
            canvasCtx.moveTo(x, y);
            canvasCtx.lineTo(
                x + this.serverState.dx / 10,
                y + this.serverState.dy / 10,
            ); // Scale down for better visualization
            canvasCtx.strokeStyle = '#FF0000';
            canvasCtx.lineWidth = 2;
            canvasCtx.stroke();
        }

        // Draw direction indicator
        canvasCtx.beginPath();
        canvasCtx.moveTo(x, y);
        canvasCtx.lineTo(
            x + Math.cos(dir) * (playerRadius + 4),
            y + Math.sin(dir) * (playerRadius + 4)
        );
        canvasCtx.strokeStyle = '#0000FF';
        canvasCtx.lineWidth = 2;
        canvasCtx.stroke();

        // Highlight current player
        if (this.clientState.isCurrentPlayer) {
            canvasCtx.beginPath();
            canvasCtx.arc(x, y, playerRadius + 4, 0, Math.PI * 2);
            canvasCtx.strokeStyle = '#00FF00';
            canvasCtx.lineWidth = 2;
            canvasCtx.stroke();
        }
    }

    // The cue around the player of the catch in progress, or null: corners that close in from
    // when the window opens, and stay while it is open, corners that spread out from a miss,
    // and dots from when the cooldown after it ends. A cue is { frames, startMs, plainColor },
    // with holdsLast to keep showing its last frame, and onEnd to call once it is over
    catchCue(now) {
        const indicator = this.catchIndicator;
        if (indicator?.phase === 'open') {
            return { frames: CATCH_CUES.open, startMs: indicator.startMs, plainColor: Constants.CATCH_CUE_PLAIN_COLOR, holdsLast: true };
        }
        if (indicator?.phase !== 'missed') return null;
        if (now < indicator.endMs) {
            return { frames: CATCH_CUES.missed, startMs: indicator.startMs, plainColor: Constants.CATCH_CUE_PLAIN_MISSED_COLOR };
        }
        return {
            frames: CATCH_CUES.ready,
            startMs: indicator.endMs,
            plainColor: Constants.CATCH_CUE_PLAIN_COLOR,
            onEnd: () => { this.catchIndicator = null; },
        };
    }

    // Draws the frame of the catch's cue that is due, centred on the player
    renderCatchCue(canvasCtx, timestamp, x, y, playerRadius) {
        const now = timestamp ?? performance.now();
        const cue = this.catchCue(now);
        const frame = PlayerGameObject.cueFrame(cue, now);
        if (frame === null) return;

        const scale = playerRadius / Constants.PLAYER_RADIUS_PX;
        if (sprites.isLoaded('cues')) {
            PlayerGameObject.drawCueSprite(canvasCtx, cue.frames[frame], x, y, scale);
            return;
        }
        canvasCtx.beginPath();
        canvasCtx.arc(x, y, playerRadius + Constants.CATCH_CUE_PLAIN_LINE_WIDTH, 0, Math.PI * 2);
        canvasCtx.lineWidth = Constants.CATCH_CUE_PLAIN_LINE_WIDTH;
        canvasCtx.strokeStyle = cue.plainColor;
        canvasCtx.stroke();
    }

    // The cue at the bow, like catchCue()'s, or null: a glint from when the shot is fully
    // charged, a puff from when it breaks, and, while the player has an arrow to shoot, a pip
    // from when the cooldown of a shot or break ends. Every player's shows; only the player's
    // own is heard (OWN_ONLY_SOUNDS)
    shotCue() {
        const indicator = this.shotIndicator;
        if (indicator?.phase === 'charging') {
            // A charging shot stays until the server ends it
            return {
                frames: SHOT_CUES.fullCharge,
                startMs: indicator.startMs + Constants.SHOT_FULL_CHARGE_SEC * 1000,
                plainColor: Constants.SHOT_CUE_PLAIN_FULL_COLOR,
            };
        }
        if (indicator?.phase === 'broken') {
            // The pip is next
            return {
                frames: SHOT_CUES.broken,
                startMs: indicator.startMs,
                plainColor: Constants.SHOT_CUE_PLAIN_BROKEN_COLOR,
                onEnd: () => { this.shotIndicator = null; },
            };
        }
        if (!this.shotCooldown) return null;
        return {
            frames: this.hasArrows() ? SHOT_CUES.ready : [],
            startMs: this.shotCooldown.endMs,
            plainColor: Constants.SHOT_CUE_PLAIN_READY_COLOR,
            onEnd: () => { this.shotCooldown = null; },
        };
    }

    // Draws the frame of the shot's cue that is due, centred a little past the edge of the
    // player's circle along the aim, where the bow points
    renderShotCue(canvasCtx, timestamp, x, y, playerRadius, dir) {
        const cue = this.shotCue();
        const frame = PlayerGameObject.cueFrame(cue, timestamp ?? performance.now());
        if (frame === null) return;

        // A giant's cue is as much bigger as it is
        const scale = playerRadius / Constants.PLAYER_RADIUS_PX;
        const aim = snapAim(dir);
        const distance = playerRadius + Constants.SHOT_CUE_OFFSET_PX * scale;
        const cx = x + Math.cos(aim) * distance;
        const cy = y + Math.sin(aim) * distance;
        if (sprites.isLoaded('cues')) {
            PlayerGameObject.drawCueSprite(canvasCtx, cue.frames[frame], cx, cy, scale);
            return;
        }
        // Until the sheet loads, a square that shrinks
        const side = (cue.frames.length - frame) * 2 * ART_SCALE * scale;
        canvasCtx.fillStyle = cue.plainColor;
        canvasCtx.fillRect(cx - side / 2, cy - side / 2, side, side);
    }

    // The index of the frame of the cue that is due at now, or null for none: before it
    // starts, and once it is over, when its onEnd is called. A cue that holds its last frame
    // is never over
    static cueFrame(cue, now) {
        if (!cue) return null;
        const frame = Math.floor((now - cue.startMs) / (Constants.CUE_FRAME_SEC * 1000));
        if (frame < 0) return null;
        if (frame < cue.frames.length) return frame;
        if (cue.holdsLast) return cue.frames.length - 1;
        cue.onEnd?.();
        return null;
    }

    // Draws a frame of the cue sheet centred on (x, y), scale times its usual size
    static drawCueSprite(canvasCtx, name, x, y, scale) {
        const { w, h } = FRAMES[name];
        sprites.draw(canvasCtx, name, x - w * ART_SCALE * scale / 2, y - h * ART_SCALE * scale / 2, { scale });
    }

    onDiedAnimation(eventData) {

        const startTime = performance.now();
        let visible = true;
        let lastToggle = startTime;

        const blinkAnimation = (canvasCtx, timestamp) => {
            // A new round can start before the time is up
            if (!this.serverState.dead) return false;
            if ((timestamp - startTime) / 1000.0 >= Constants.PLAYER_DIED_ANIMATION_TIME_SEC) {
                return false; // Animation complete
            }

            // Toggle visibility based on blink rate
            if ((timestamp - lastToggle) / 1000.0 >= Constants.PLAYER_DIED_ANIMATION_BLINK_RATE_SEC) {
                visible = !visible;
                lastToggle = timestamp;
            }

            if (visible) {
                this.renderInternal(canvasCtx, timestamp);
            }

            return true; // Animation still active
        };

        return blinkAnimation;
    }
}

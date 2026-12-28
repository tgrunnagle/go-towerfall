import { PlayerGameObject } from './game_objects/PlayerGameObject.js';
import { BlockGameObject } from './game_objects/BlockGameObject.js';
import { ArrowGameObject } from './game_objects/ArrowGameObject.js';
import { ItemGameObject } from './game_objects/ItemGameObject.js';
import { JumpPadGameObject, SpikesGameObject, TileGameObject } from './game_objects/TileGameObject.js';
import { CrumbleGameObject } from './game_objects/CrumbleGameObject.js';
import { AnimationsManager, createBlinkPuff, createCatchFlash, createExplosionRing, createShieldPop, createSwapRing } from './AnimationsManager.js';
import { BlockLayer } from './BlockLayer.js';
import { Countdown, GO_STEP } from './Countdown.js';
import { crownedIds } from './Crown.js';
import { canSwitchTeam, drawTeamSwitchHint, queuedTeam } from './TeamSwitch.js';
import { drawPauseHint, showsPauseHint } from './Pause.js';
import { isDevMode } from './DevMode.js';
import { Constants } from './Constants.js';
import { createBurstAnimation, Impact, isReducedMotion } from './KillEffects.js';
import { KillCalls } from './KillCalls.js';
import { KillFeed, LAVA_KILLER, SPIKES_KILLER } from './KillFeed.js';
import { Lava } from './Lava.js';
import { drawMatchScore, isRoundStart } from './MatchScore.js';
import { ItemVote } from './ItemVote.js';
import { isWinningKill, Replay } from './Replay.js';
import { RoomEffects } from './RoomEffects.js';
import { OWN_ONLY_SOUNDS, SoundPlayer } from './Sounds.js';
import { ART_SCALE, FRAMES, sprites } from './Sprites.js';

export class GameStateManager {
    constructor() {
        this.gameObjects = {};
        this.spectators = [];
        this.trainingInfo = null;
        this.currentPlayerObjectId = null;
        // Whether the current player is its room's game master, which the game tells it
        this.isGameMaster = false;
        // Where the reticle is, in game coordinates as {x, y}: the last mouse position, or
        // a point along aimAngle. Null until the player aims
        this.pointer = null;
        // The angle a controller aims at in radians, null while the mouse aims
        this.aimAngle = null;
        // Where the player was drawn when its aim was last computed, as {x, y}
        this.aimOrigin = null;

        this.setCurrentPlayerObjectId = this.setCurrentPlayerObjectId.bind(this);
        this.handleGameStateUpdate = this.handleGameStateUpdate.bind(this);
        this.handleMouseMove = this.handleMouseMove.bind(this);
        this.updateAim = this.updateAim.bind(this);
        this.getAimState = this.getAimState.bind(this);
        this.getCurrentPlayerClientState = this.getCurrentPlayerClientState.bind(this);
        this.reset = this.reset.bind(this);
        this.drawSpectators = this.drawSpectators.bind(this);
        this.drawTrainingInfo = this.drawTrainingInfo.bind(this);
        this.animationManager = new AnimationsManager();
        this.blockLayer = new BlockLayer();
        this.sounds = new SoundPlayer();
        this.killFeed = new KillFeed();
        this.killCalls = new KillCalls();
        this.roomEffects = new RoomEffects();
        this.lava = new Lava();
        this.countdown = new Countdown();
        this.itemVote = new ItemVote();
        this.impact = new Impact();
        this.replay = new Replay();
        // The picture of the world shown during a hit-pause, and the start of
        // the hit-pause it was drawn for
        this.heldCanvas = null;
        this.heldPauseStartMs = null;

        this.canvasSizeX = 0;
        this.canvasSizeY = 0;

        this.startUpdateOrder();
    }

    setCanvasSize(canvasSizeX, canvasSizeY) {
        this.canvasSizeX = canvasSizeX;
        this.canvasSizeY = canvasSizeY;
    }

    reset() {
        this.gameObjects = {};
        this.currentPlayerObjectId = null;
        this.pointer = null;
        this.aimAngle = null;
        this.aimOrigin = null;
        this.trainingInfo = null;
        this.blockLayer.reset();
        this.animationManager.reset();
        this.impact.reset();
        this.heldPauseStartMs = null;
        this.killFeed.reset();
        sprites.reset();
        this.startUpdateOrder();
    }

    // Forgets which updates were applied, so that the next one applies whatever its seq.
    // Updates can arrive in another order than the server read their states in. Their
    // seq tells which is newer: it grows with each update of a room.
    startUpdateOrder() {
        // seq of the newest full update applied. It says something about every object
        this.fullUpdateSeq = 0;
        // objectId -> seq of the newest update applied that named the object, where that
        // is newer than the full one. Removed objects stay in it until the next full one
        this.objectSeqs = new Map();
        // seq of the update that trainingInfo came from
        this.trainingInfoSeq = 0;
        // seq of the list that spectators came from. These lists have an order of their own
        this.spectatorsSeq = 0;
        // How the match stands, null in free play. The next room may be in free play
        this.match = null;
        // The room's settings from the newest full update, null without any, as in a training
        // room. The next room may have others
        this.settings = null;
        // The settings that wait for the next round, from the newest full update, null while none
        // wait
        this.pendingSettings = null;
        // seq of the update that match came from
        this.matchSeq = 0;
        // The lava of that match
        this.lava.reset();
        this.countdown.reset();
        this.itemVote.reset();
        // The effects of room items, which the next room may not have
        this.roomEffects.reset();
        // Pictures of a match, which the next room may not have
        this.replay.reset();
        // The kills of the last room
        this.killCalls.forgetMatch();
        this.markLeader();
    }

    // Whether a newer update than seq has been applied to the object. Never for an
    // update without a seq
    isOutdated(objectId, seq) {
        return seq < Math.max(this.fullUpdateSeq, this.objectSeqs.get(objectId) ?? 0);
    }

    // Remembers the seq of an applied update as the newest one for each object it named.
    // A full update covers every object, so it replaces their older records
    recordUpdateOrder({ seq, fullUpdate, objectStates }) {
        if (seq == null) return;

        for (const objectId of Object.keys(objectStates ?? {})) {
            if (!this.isOutdated(objectId, seq)) this.objectSeqs.set(objectId, seq);
        }
        if (fullUpdate && seq > this.fullUpdateSeq) {
            this.fullUpdateSeq = seq;
            for (const [objectId, objectSeq] of this.objectSeqs) {
                if (objectSeq <= seq) this.objectSeqs.delete(objectId);
            }
        }
    }

    setCurrentPlayerObjectId(id) {
        this.currentPlayerObjectId = id;
        if (this.currentPlayerObjectId in this.gameObjects) {
            this.gameObjects[this.currentPlayerObjectId].setClientState(true, 'isCurrentPlayer');
        }
    }

    // Applies an update, except to the objects a newer one has been applied to
    handleGameStateUpdate(payload) {
        if (payload.objectStates) {
            // Remove items not in the payload if this is a full update. One that this payload
            // reports as destroyed stays until that event below, which draws its animation
            if (payload.fullUpdate) {
                const destroyedIds = new Set(payload.events
                    ?.filter(({ type }) => type === 'object_destroyed').map(({ data }) => data.objectID));
                Object.keys(this.gameObjects).forEach(function (objectId) {
                    if (!(objectId in payload.objectStates) && !destroyedIds.has(objectId) && !this.isOutdated(objectId, payload.seq)) {
                        delete this.gameObjects[objectId];
                    }
                }, this);
            }

            // Process the payload
            Object.keys(payload.objectStates).forEach(function (objectId) {
                if (this.isOutdated(objectId, payload.seq)) return;

                // Create new objects
                if (!(objectId in this.gameObjects)) {
                    // null values indicate an object was destroyed, so we can skip it here
                    if (!payload.objectStates[objectId]) return;

                    switch (payload.objectStates[objectId].objectType) {
                        case 'player':
                            this.gameObjects[objectId] = new PlayerGameObject(
                                {
                                    ...payload.objectStates[objectId],
                                },
                            );
                            break;
                        case 'block':
                            this.gameObjects[objectId] = new BlockGameObject(
                                {
                                    ...payload.objectStates[objectId],
                                },
                            );
                            break;
                        case 'arrow':
                            this.gameObjects[objectId] = new ArrowGameObject(
                                {
                                    ...payload.objectStates[objectId],
                                },
                            );
                            break;
                        case 'item':
                            this.gameObjects[objectId] = new ItemGameObject(
                                {
                                    ...payload.objectStates[objectId],
                                },
                            );
                            break;
                        case 'jump_pad':
                            this.gameObjects[objectId] = new JumpPadGameObject({ ...payload.objectStates[objectId] });
                            break;
                        case 'spikes':
                            this.gameObjects[objectId] = new SpikesGameObject({ ...payload.objectStates[objectId] });
                            break;
                        case 'crumble':
                            this.gameObjects[objectId] = new CrumbleGameObject({ ...payload.objectStates[objectId] });
                            break;
                        default:
                            console.error('Unknown object type: ' + payload.objectStates[objectId].objectType);
                            return;
                    }
                }
                // Update existing objects
                else {
                    // update only the server state
                    const gameObject = this.gameObjects[objectId];
                    const prevState = gameObject.serverState;
                    gameObject.setServerState({
                        ...payload.objectStates[objectId],
                    });
                    gameObject.changeSounds(prevState, gameObject.serverState).forEach(sound => {
                        this.playSoundOf(gameObject.soundPlayerId(), sound);
                    });
                }

                // Check if this object is the current player
                if (objectId === this.currentPlayerObjectId) {
                    this.gameObjects[objectId].setClientState(true, 'isCurrentPlayer');
                }
                // What the server's sim clock read when it sent this state
                this.gameObjects[objectId].setClientState(payload.simTimeMs, 'simTimeMs');
            }, this);
        } else {
            // For full updates with no game objects, reset all objects
            if (payload.fullUpdate) {
                Object.keys(this.gameObjects).forEach(objectId => {
                    if (!this.isOutdated(objectId, payload.seq)) delete this.gameObjects[objectId];
                });
            }
            this.animationManager.reset();
        }
        // A full update says which theme its blocks are drawn with. One older than the last full
        // update applied may be of a map the room has left
        if (payload.fullUpdate && payload.mapTheme && !(payload.seq < this.fullUpdateSeq)) {
            this.blockLayer.setTheme(payload.mapTheme);
        }
        // A full update also carries the room's settings, and one older than the last applied
        // may be of settings the room no longer has
        if (payload.fullUpdate && !(payload.seq < this.fullUpdateSeq)) {
            this.settings = payload.settings ?? null;
            this.pendingSettings = payload.pendingSettings ?? null;
        }
        this.recordUpdateOrder(payload);

        if (payload.events) {
            payload.events.forEach(event => { // An event that names an object the client does not hold is ignored; later events still apply
                switch (event.type) {
                    case "object_created":
                        const createdId = event.data["objectID"];
                        this.animationManager.registerAnimation(this.gameObjects[createdId]?.onCreateAnimation?.(event.data));
                        break;
                    case "object_destroyed":
                        const destroyedId = event.data["objectID"];
                        this.animationManager.registerAnimation(this.gameObjects[destroyedId]?.onDestroyAnimation?.(event.data));
                        if (!this.isOutdated(destroyedId, payload.seq)) delete this.gameObjects[destroyedId];
                        break;
                    case "player_died":
                        this.handlePlayerDied(event.data, payload.simTimeMs ?? performance.now());
                        break;
                    case "arrow_caught":
                        this.animationManager.registerAnimation(createCatchFlash(event.data.x, event.data.y));
                        break;
                    case "explosion":
                        this.animationManager.registerAnimation(createExplosionRing(event.data.x, event.data.y, event.data.radius));
                        break;
                    case "shield_popped":
                        this.animationManager.registerAnimation(createShieldPop(event.data.x, event.data.y));
                        this.playSoundOf(event.data.objectID, 'shieldPop');
                        break;
                    case "swap":
                        this.animationManager.registerAnimation(createSwapRing(event.data.x1, event.data.y1));
                        this.animationManager.registerAnimation(createSwapRing(event.data.x2, event.data.y2));
                        break;
                    case "blink":
                        this.animationManager.registerAnimation(createBlinkPuff(event.data.x1, event.data.y1));
                        this.animationManager.registerAnimation(createBlinkPuff(event.data.x2, event.data.y2));
                        break;
                    case "jump_pad_used":
                        this.handleJumpPadUsed(event.data);
                        break;
                    case "collision":
                        // Where a block stopped a player, a debugging aid
                        if (isDevMode()) this.animationManager.registerAnimation(this.animationManager.createCollisionAnimation(event.data));
                        break;
                    default:
                        console.error('Unknown event type: ' + event.type);
                        return;
                }
            });
        }

        // Store training info for overlay display
        if (payload.trainingInfo && !(payload.seq < this.trainingInfoSeq)) {
            this.trainingInfo = payload.trainingInfo;
            this.trainingInfoSeq = payload.seq ?? this.trainingInfoSeq;
        }

        // Store how the match stands for the score and the countdown
        if (payload.match && !(payload.seq < this.matchSeq)) {
            const previousMatch = this.match;
            this.match = payload.match;
            this.matchSeq = payload.seq ?? this.matchSeq;
            this.lava.update(payload.match.lava, payload.simTimeMs);
            if (this.match.phase !== previousMatch?.phase) this.replay.end();
            if (isWinningKill(previousMatch, this.match, payload.events)) this.replay.start(performance.now());
            if (isRoundStart(previousMatch, this.match)) {
                if (this.match.round === 1) this.killCalls.forgetMatch();
                else this.killCalls.forgetRound();
            }
            this.countdown.update(payload.match, payload.simTimeMs);
            this.itemVote.update(payload.match.itemVote, payload.simTimeMs);
        } else if (payload.fullUpdate && this.match && !(payload.seq < this.matchSeq)) {
            // A full update of a match room always has match, so the room has switched to free
            // play: the score, the crowns, the lava, the countdown, the item vote and the phase go
            this.match = null;
            this.matchSeq = payload.seq ?? this.matchSeq;
            this.lava.reset();
            this.countdown.reset();
            this.itemVote.reset();
            this.replay.end();
            this.killCalls.forgetMatch();
        }

        this.roomEffects.update(payload);
        this.markLeader();
    }

    // Tells each player whether it leads the match, alone or with its team, which gives it a crown
    markLeader() {
        const crowned = crownedIds(this.match);
        Object.entries(this.gameObjects).forEach(([objectId, gameObject]) => {
            if (gameObject instanceof PlayerGameObject) gameObject.setClientState(crowned.has(objectId), 'isLeader');
        });
    }

    // A pad threw a player up: the pad at (x, y) springs open, and sounds. The server does not
    // send it to the others while a cloak hides the player
    handleJumpPadUsed({ objectID, x, y }) {
        const pad = Object.values(this.gameObjects).find(gameObject =>
            gameObject instanceof JumpPadGameObject && gameObject.serverState.x === x && gameObject.serverState.y === y);
        pad?.throwSomebody(performance.now());
        this.playSoundOf(objectID, 'jumpPad');
    }

    // timeMs is when the player died, on the server's sim clock. A death in the lava or in spikes
    // gives nobody a kill, so it calls out nothing
    handlePlayerDied(data, timeMs) {
        const { objectID: victimId, killerID: killerId, cause, x, y } = data;
        const victim = this.gameObjects[victimId];
        if (victim instanceof PlayerGameObject) {
            this.animationManager.registerAnimation(victim.onDiedAnimation(data));
            this.animationManager.registerAnimation(createBurstAnimation(x, y, victim.getPlayerColor()));
        }

        const killer = cause === 'lava' ? LAVA_KILLER
            : cause === 'spikes' ? SPIKES_KILLER
                : this.describePlayer(killerId);
        this.killFeed.add(killer, this.describePlayer(victimId), this.killCalls.call(killerId, victimId, timeMs));
        this.playSoundOf(killerId, 'kill');

        if (!isReducedMotion()) {
            this.impact.start(performance.now(), this.isCurrentPlayer(killerId) || this.isCurrentPlayer(victimId));
        }
    }

    // A player's name and colour for the kill feed, or null for one not held
    describePlayer(objectId) {
        const player = this.gameObjects[objectId];
        return player instanceof PlayerGameObject
            ? { name: player.serverState.name, color: player.getPlayerColor() }
            : null;
    }

    // Plays a sound that a player causes, unless a cloak hides that player from this client
    playSoundOf(playerId, sound) {
        const player = this.gameObjects[playerId];
        if (player instanceof PlayerGameObject && player.isHidden()) return;
        this.playSound(sound, this.isCurrentPlayer(playerId));
    }

    // Plays a sound, quieter if another player caused it, and not at all if another player
    // caused one of OWN_ONLY_SOUNDS
    playSound(sound, isOwn) {
        if (!isOwn && OWN_ONLY_SOUNDS.has(sound)) return;
        this.sounds.play(sound, isOwn);
    }

    isCurrentPlayer(objectId) {
        return objectId != null && objectId === this.currentPlayerObjectId;
    }

    handleSpectatorsUpdate(payload) {
        // One older than the list shown may be out of date
        if (!payload.spectators || payload.seq < this.spectatorsSeq) return;
        this.spectators = payload.spectators;
        this.spectatorsSeq = payload.seq ?? this.spectatorsSeq;
    }

    render(canvasCtx, timestamp) {
        this.playTimedSounds(timestamp);
        this.renderWorldOrReplay(canvasCtx, timestamp);
        this.drawSpectators(canvasCtx);
        const matchScoreBottom = this.match
            ? drawMatchScore(canvasCtx, this.match, this.canvasSizeX / 2, Constants.OVERLAY_MARGIN_PX,
                queuedTeam(this.match, this.currentPlayerObjectId))
            : 0;
        this.roomEffects.drawBanners(canvasCtx, timestamp, this.canvasSizeX / 2, matchScoreBottom + Constants.OVERLAY_MARGIN_PX);
        this.lava.drawWarning(canvasCtx, timestamp, this.canvasSizeX / 2, this.canvasSizeY / 3);
        let hintBottom = this.canvasSizeY - Constants.OVERLAY_MARGIN_PX;
        // Not over the floor of a living player during a round, who can switch all the same
        if (this.canSwitchTeam() && (this.match.phase !== 'playing' || this.isCurrentPlayerDead())) {
            hintBottom = drawTeamSwitchHint(canvasCtx, this.match, this.currentPlayerObjectId, this.canvasSizeX / 2, hintBottom) - Constants.OVERLAY_MARGIN_PX;
        }
        if (showsPauseHint(this.match, this.isGameMaster)) {
            drawPauseHint(canvasCtx, this.canvasSizeX / 2, hintBottom);
        }
        if (this.isWatching()) {
            this.itemVote.draw(canvasCtx, timestamp, this.canvasSizeX / 2, hintBottom,
                { canVote: this.isCurrentPlayerDead() });
        }
        const trainingInfoBottom = this.drawTrainingInfo(canvasCtx);
        this.killFeed.render(canvasCtx, timestamp, this.canvasSizeX - Constants.OVERLAY_MARGIN_PX,
            trainingInfoBottom + Constants.OVERLAY_MARGIN_PX);
        this.countdown.draw(canvasCtx, timestamp, this.canvasSizeX / 2, this.canvasSizeY / 2);
        this.drawReticle(canvasCtx);
    }

    // No message says that a shot is fully charged, that a catch window opens or closes, that
    // the bow, the catch or the dash is ready again after a cooldown, that a fuse ticks or that
    // a step of the countdown starts: the times the client keeps tell. The fuse is heard from a player that a cloak hides too
    playTimedSounds(timestamp) {
        const step = this.countdown.takeStep(timestamp);
        if (step) this.sounds.play(step === GO_STEP ? 'go' : 'countdown', true);
        Object.entries(this.gameObjects).forEach(([objectId, gameObject]) => {
            if (!(gameObject instanceof PlayerGameObject)) return;
            if (gameObject.takeFullCharge(timestamp)) this.playSound('fullCharge', this.isCurrentPlayer(objectId));
            if (gameObject.takeShotReady(timestamp)) this.playSound('ready', this.isCurrentPlayer(objectId));
            if (gameObject.takeDashReady(timestamp)) this.playSound('dashReady', this.isCurrentPlayer(objectId));
            gameObject.takeCatchSounds(timestamp).forEach(sound => this.playSound(sound, this.isCurrentPlayer(objectId)));
            if (gameObject.takeFuseTick(timestamp)) this.sounds.play('fuseTick', this.isCurrentPlayer(objectId));
        });
    }

    // Draws the replay of a winning kill, or the world, which in a match is kept for a replay
    // as it was drawn, without the overlays
    renderWorldOrReplay(canvasCtx, timestamp) {
        const { canvas } = canvasCtx;
        const isOnPage = canvas.width > 0 && canvas.height > 0;
        // The browser's Back button leaves the game without a cleanup
        if (!isOnPage) this.replay.reset();
        if (this.replay.draw(canvasCtx, timestamp, this.canvasSizeX, this.canvasSizeY)) return;

        this.renderWorld(canvasCtx, timestamp);
        if (this.match && isOnPage) this.replay.keep(canvas, timestamp, this.canvasSizeX, this.canvasSizeY);
    }

    // Draws the world, or during a hit-pause the picture of it from the first
    // frame of the pause. What render() draws over the world is never held.
    renderWorld(canvasCtx, timestamp) {
        // A canvas that is off the page, as after the browser's Back button, has
        // no size, and drawing a picture without a size throws
        const { width, height } = canvasCtx.canvas;
        if (!width || !height || !this.impact.isPaused(timestamp)) {
            this.drawWorld(canvasCtx, timestamp);
            return;
        }

        if (this.heldPauseStartMs !== this.impact.pauseStartMs) {
            this.heldPauseStartMs = this.impact.pauseStartMs;
            this.heldCanvas ??= document.createElement('canvas');
            this.heldCanvas.width = width;
            this.heldCanvas.height = height;
            const heldCtx = this.heldCanvas.getContext('2d');
            heldCtx.setTransform(canvasCtx.getTransform());
            this.drawWorld(heldCtx, timestamp);
        }
        canvasCtx.imageSmoothingEnabled = false;
        canvasCtx.drawImage(this.heldCanvas, 0, 0, this.canvasSizeX, this.canvasSizeY);
    }

    // Draws everything in the game, moved as one by the shake of a kill
    drawWorld(canvasCtx, timestamp) {
        const shake = this.impact.shakeOffset(timestamp);
        canvasCtx.save();
        if (shake.x || shake.y) {
            // The moved block layer leaves a strip at the edges uncovered
            canvasCtx.fillStyle = this.blockLayer.backdropColor;
            canvasCtx.fillRect(0, 0, this.canvasSizeX, this.canvasSizeY);
            canvasCtx.translate(shake.x, shake.y);
        }

        // Covers the whole canvas unless shaken (see above), so there is no need to clear it
        const blocks = Object.values(this.gameObjects).filter(gameObject => gameObject instanceof BlockGameObject);
        // Jump pads and spikes that are off are not drawn, and leave their cells to the backdrop
        const tiles = Object.values(this.gameObjects)
            .filter(gameObject => gameObject instanceof TileGameObject && !this.isFeatureOff(gameObject.feature()));
        const crumbles = Object.values(this.gameObjects).filter(gameObject => gameObject instanceof CrumbleGameObject);
        const taken = [...tiles.map(tile => tile.cell()), ...crumbles.flatMap(crumble => crumble.cells())];
        this.blockLayer.render(canvasCtx, blocks, this.canvasSizeX, this.canvasSizeY, taken);
        this.roomEffects.drawTint(canvasCtx, timestamp, this.canvasSizeX, this.canvasSizeY);
        // Jump pads, spikes and crumbling platforms, over the blocks and under the players
        tiles.forEach(tile => tile.drawTile(canvasCtx, timestamp, this.blockLayer.theme ?? undefined));
        crumbles.forEach(crumble => crumble.drawCrumble(canvasCtx, timestamp, this.blockLayer.theme ?? undefined));

        Object.values(this.gameObjects).forEach(gameObject => {
            gameObject.render(canvasCtx, timestamp);
        });
        // Under the animations, so that a death in it is seen
        this.lava.draw(canvasCtx, timestamp, this.canvasSizeX, this.canvasSizeY);
        this.animationManager.render(canvasCtx, timestamp);
        canvasCtx.restore();
    }

    // Whether the room's settings turn off an optional feature, named as in disabledFeatures
    isFeatureOff(name) {
        return this.settings?.disabledFeatures?.includes(name) ?? false;
    }

    drawSpectators(canvasCtx) {
        if (!this.spectators || this.spectators.length === 0) return;
        canvasCtx.fillStyle = Constants.SPECTATOR_TEXT_COLOR;
        canvasCtx.font = Constants.SPECTATOR_TEXT_FONT;
        canvasCtx.textBaseline = 'top';
        canvasCtx.textAlign = 'left';
        canvasCtx.fillText('Spectators:', Constants.SPECTATOR_TEXT_OFFSET_X, Constants.SPECTATOR_TEXT_OFFSET_Y);
        this.spectators.forEach((spectator, index) => {
            canvasCtx.fillText(
                spectator,
                Constants.SPECTATOR_TEXT_OFFSET_X,
                Constants.SPECTATOR_TEXT_OFFSET_Y + ((index + 1) * Constants.SPECTATOR_TEXT_LINE_HEIGHT)
            );
        });
    }

    // Draws the training box, if there is one, and returns where it ends
    drawTrainingInfo(canvasCtx) {
        if (!this.trainingInfo) return 0;

        const padding = Constants.TRAINING_TEXT_PADDING;
        const lineHeight = Constants.TRAINING_TEXT_LINE_HEIGHT;

        // Build the text lines
        const lines = [
            `Training Mode - ${this.trainingInfo.tickMultiplier}x Speed`,
            `Episode: ${this.trainingInfo.episode}`,
            `Kills: ${this.trainingInfo.totalKills}`,
            `Time: ${this.trainingInfo.elapsedTime.toFixed(1)}s`
        ];

        // Calculate box dimensions
        canvasCtx.font = Constants.TRAINING_TEXT_FONT;
        const maxWidth = Math.max(...lines.map(line => canvasCtx.measureText(line).width));
        const boxWidth = maxWidth + padding * 2;
        const boxHeight = lines.length * lineHeight + padding * 2;

        // Position in top-right corner
        const boxX = this.canvasSizeX - boxWidth - Constants.OVERLAY_MARGIN_PX;
        const boxY = Constants.OVERLAY_MARGIN_PX;

        // Draw background
        canvasCtx.fillStyle = Constants.TRAINING_TEXT_BG_COLOR;
        canvasCtx.fillRect(boxX, boxY, boxWidth, boxHeight);

        // Draw text
        canvasCtx.fillStyle = Constants.TRAINING_TEXT_COLOR;
        canvasCtx.textBaseline = 'top';
        canvasCtx.textAlign = 'left';

        lines.forEach((line, index) => {
            canvasCtx.fillText(
                line,
                boxX + padding,
                boxY + padding + index * lineHeight
            );
        });

        return boxY + boxHeight;
    }

    handleMouseMove(x, y) {
        this.pointer = { x, y };
        this.endPadAim();
    }

    hasCurrentPlayer() {
        return this.currentPlayerObjectId in this.gameObjects;
    }

    // Whether this client has a player, and it is dead
    isCurrentPlayerDead() {
        return Boolean(this.gameObjects[this.currentPlayerObjectId]?.serverState.dead);
    }

    // Whether this client only watches the game: as a spectator, which has no player, or with
    // its player dead
    isWatching() {
        return !this.hasCurrentPlayer() || this.isCurrentPlayerDead();
    }

    // Whether the current player may switch teams, now or at the next round (see TeamSwitch.js)
    canSwitchTeam() {
        return this.hasCurrentPlayer() && canSwitchTeam(this.match, this.currentPlayerObjectId);
    }

    // The candidate of the item vote that the key or the D-pad button at a place from 0 votes
    // for, or null unless the player can vote now: it is dead and the vote is open
    itemVoteKind(index, timestamp) {
        return this.isCurrentPlayerDead() ? this.itemVote.kindAt(index, timestamp) : null;
    }

    // Aims at an angle instead of at the mouse, until endPadAim(). Without an angle
    // the aim stays where it is, which before any aim is the one the server has.
    handlePadAim(angle = null) {
        const player = this.gameObjects[this.currentPlayerObjectId];
        if (!player) return;
        this.aimAngle = angle ?? (this.pointer ? player.clientState.dir : player.serverState.dir);
    }

    // Lets the mouse aim again
    endPadAim() {
        this.aimAngle = null;
    }

    // Points the current player at the pointer, or the pointer along the angle a
    // controller aims at. Called every frame, since the player moves under a pointer
    // that is still.
    updateAim(timestamp) {
        const player = this.gameObjects[this.currentPlayerObjectId];
        if (!player || (!this.pointer && this.aimAngle == null)) return;

        // Aim from where the player is drawn this frame
        const { predictedX, predictedY } = player.interpPosition(timestamp);
        this.aimOrigin = { x: predictedX, y: predictedY };
        if (this.aimAngle == null) {
            player.setClientState(Math.atan2(this.pointer.y - predictedY, this.pointer.x - predictedX), 'dir');
        } else {
            player.setClientState(this.aimAngle, 'dir');
            this.pointer = this.pointAlongAim(Constants.PAD_RETICLE_DISTANCE_PX);
        }
    }

    // The point at a distance from where the player is drawn, along its aim. Only
    // after updateAim() has computed one.
    pointAlongAim(distance) {
        const { dir } = this.gameObjects[this.currentPlayerObjectId].clientState;
        return {
            x: this.aimOrigin.x + distance * Math.cos(dir),
            y: this.aimOrigin.y + distance * Math.sin(dir),
        };
    }

    // The current player's aim next to the last one the server sent, or null
    // while there is no player or no pointer position
    getAimState() {
        const player = this.gameObjects[this.currentPlayerObjectId];
        if (!this.pointer || !player) return null;

        return {
            aim: player.clientState.dir,
            serverAim: player.serverState.dir,
            alive: !player.serverState.dead,
        };
    }

    getCurrentPlayerClientState() {
        return this.currentPlayerObjectId && this.currentPlayerObjectId in this.gameObjects
            ? { ...this.gameObjects[this.currentPlayerObjectId].clientState }
            : null;
    }

    // Not for a spectator, who has nothing to aim
    isReticleShown() {
        return Boolean(this.pointer && this.gameObjects[this.currentPlayerObjectId]);
    }

    // Marks the pointer position the aim is computed from
    drawReticle(canvasCtx) {
        if (!this.isReticleShown()) return;

        const { x, y } = this.pointer;
        if (sprites.isLoaded('items')) {
            const { w, h } = FRAMES.reticle;
            sprites.draw(canvasCtx, 'reticle', x - w * ART_SCALE / 2, y - h * ART_SCALE / 2);
        } else {
            this.drawPlainReticle(canvasCtx, x, y);
        }
    }

    drawPlainReticle(canvasCtx, x, y) {
        const radius = Constants.RETICLE_RADIUS_PX;
        const tick = Constants.RETICLE_TICK_PX;

        canvasCtx.save();
        canvasCtx.beginPath();
        canvasCtx.arc(x, y, radius, 0, Math.PI * 2);
        // A tick across the ring on each side, leaving the centre open
        for (const [dx, dy] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) {
            canvasCtx.moveTo(x + dx * (radius - tick), y + dy * (radius - tick));
            canvasCtx.lineTo(x + dx * (radius + tick), y + dy * (radius + tick));
        }
        // The same path twice, so a light outline shows it over dark blocks
        canvasCtx.lineWidth = Constants.RETICLE_LINE_WIDTH + 2 * Constants.RETICLE_OUTLINE_PX;
        canvasCtx.strokeStyle = Constants.RETICLE_OUTLINE_COLOR;
        canvasCtx.stroke();
        canvasCtx.lineWidth = Constants.RETICLE_LINE_WIDTH;
        canvasCtx.strokeStyle = Constants.RETICLE_COLOR;
        canvasCtx.stroke();
        canvasCtx.restore();
    }
}

export default GameStateManager;
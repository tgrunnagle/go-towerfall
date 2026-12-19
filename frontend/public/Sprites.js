import { ROOM_THEMES } from './RoomThemes.js';

// Canvas pixels (in game coordinates) per art pixel, each way
export const ART_SCALE = 2;

// Name of the sheet with a room theme's backdrop
export function backdropSheet(theme) {
    return `backdrop-${theme}`;
}

// File in sprites/ for each sheet, at one image pixel per art pixel
export const SHEETS = {
    player: 'player.png',
    items: 'items.png',
    tiles: 'tiles.png',
    crown: 'crown.png', // drawn by scripts/generate-art.js
    cues: 'cues.png', // drawn by scripts/generate-art.js
    // The backdrop of each room theme, the size of a room. Drawn whole, so without frames
    ...Object.fromEntries(Object.keys(ROOM_THEMES).map(theme => [backdropSheet(theme), `${backdropSheet(theme)}.png`])),
};

const playerFrame = (column, row) => ({ sheet: 'player', x: column * 20, y: row * 20, w: 20, h: 20 });
const bowFrame = (column) => ({ sheet: 'items', x: column * 16, y: 0, w: 16, h: 15 });
const cueFrame = (column) => ({ sheet: 'cues', x: column * 11, y: 0, w: 11, h: 11 });
const catchCueFrame = (column) => ({ sheet: 'cues', x: column * 24, y: 11, w: 24, h: 24 });

// The frames of each cue at the bow, in the order they show (see renderShotCue in
// PlayerGameObject.js)
export const SHOT_CUES = {
    fullCharge: ['chargeGlint0', 'chargeGlint1', 'chargeGlint2'],
    broken: ['breakPuff0', 'breakPuff1', 'breakPuff2'],
    ready: ['readyPip0', 'readyPip1'],
};

// The frames of each cue around a catching player, in the order they show (see renderCatchCue
// in PlayerGameObject.js)
export const CATCH_CUES = {
    open: ['catchOpen0', 'catchOpen1'],
    missed: ['catchMiss0', 'catchMiss1'],
    ready: ['catchReady0', 'catchReady1'],
};

// The tiles of a room theme, in the order of their columns in the tile sheet,
// which has a row per theme: inside a block, on top of one, standing on one, and
// hanging from one, the cells of a crumbling platform (its left end, two kinds of
// middle, and its right end), then a jump pad at rest and thrown open, and spikes,
// which look the same in every theme
export const TILES = [
    'Fill0', 'Fill1', 'Fill2', 'Top0', 'Top1', 'Plant0', 'Plant1', 'Hang',
    'CrumbleLeft', 'Crumble0', 'Crumble1', 'CrumbleRight',
    'JumpPad', 'JumpPadUp', 'Spikes',
];
const tileFrames = Object.keys(ROOM_THEMES).flatMap((theme, row) => TILES.map(
    (tile, column) => [theme + tile, { sheet: 'tiles', x: column * 10, y: row * 10, w: 10, h: 10 }]));

// Each named sprite's rectangle in its sheet, in art pixels. Everything with a
// direction is drawn facing right, except the arrow icon.
export const FRAMES = {
    legsIdle: playerFrame(0, 0),
    legsRun0: playerFrame(1, 0),
    legsRun1: playerFrame(2, 0),
    legsRun2: playerFrame(3, 0),
    legsRun3: playerFrame(4, 0),
    legsRise: playerFrame(0, 1),
    legsFall: playerFrame(1, 1),
    // Head and torso without the hood and tunic, which are grey in their own
    // frame so that they can be tinted
    body: playerFrame(2, 1),
    bodyTint: playerFrame(3, 1),

    // Bow and arm, from the string at rest to fully drawn
    bow0: bowFrame(0),
    bow1: bowFrame(1),
    bow2: bowFrame(2),
    bow3: bowFrame(3),
    arrow: { sheet: 'items', x: 0, y: 16, w: 10, h: 5 },
    specialArrow: { sheet: 'items', x: 0, y: 24, w: 10, h: 7 }, // an arrow with an item's power, if its kind has no frame of its own
    swapArrow: { sheet: 'items', x: 12, y: 24, w: 10, h: 7 },
    arrowIcon: { sheet: 'items', x: 12, y: 16, w: 5, h: 7 },
    marker: { sheet: 'items', x: 20, y: 16, w: 7, h: 5 },
    reticle: { sheet: 'items', x: 28, y: 16, w: 15, h: 15 },
    bomb: { sheet: 'items', x: 44, y: 15, w: 12, h: 16 },
    bombIcon: { sheet: 'items', x: 58, y: 16, w: 5, h: 7 },
    shield: { sheet: 'items', x: 0, y: 32, w: 12, h: 14 },
    swap: { sheet: 'items', x: 14, y: 32, w: 12, h: 13 },
    swapIcon: { sheet: 'items', x: 58, y: 24, w: 5, h: 7 },
    bouncyArrow: { sheet: 'items', x: 28, y: 32, w: 10, h: 7 },
    bouncy: { sheet: 'items', x: 40, y: 32, w: 12, h: 12 },
    bouncyIcon: { sheet: 'items', x: 54, y: 32, w: 5, h: 7 },
    mine: { sheet: 'items', x: 0, y: 48, w: 14, h: 10 },
    mineIcon: { sheet: 'items', x: 16, y: 48, w: 5, h: 7 },
    split: { sheet: 'items', x: 22, y: 48, w: 12, h: 11 },
    splitArrow: { sheet: 'items', x: 36, y: 48, w: 10, h: 7 },
    splitIcon: { sheet: 'items', x: 48, y: 48, w: 5, h: 7 },
    lowGravity: { sheet: 'items', x: 54, y: 48, w: 10, h: 10 },
    ghostArrow: { sheet: 'items', x: 0, y: 64, w: 10, h: 7 },
    ghost: { sheet: 'items', x: 12, y: 64, w: 12, h: 12 },
    ghostIcon: { sheet: 'items', x: 26, y: 64, w: 5, h: 7 },
    blink: { sheet: 'items', x: 32, y: 64, w: 12, h: 12 },
    blinkArrow: { sheet: 'items', x: 46, y: 64, w: 10, h: 7 },
    blinkIcon: { sheet: 'items', x: 58, y: 64, w: 5, h: 7 },
    blackHole: { sheet: 'items', x: 0, y: 80, w: 12, h: 12 },
    blackHoleArrow: { sheet: 'items', x: 14, y: 82, w: 10, h: 7 },
    blackHoleIcon: { sheet: 'items', x: 26, y: 82, w: 5, h: 7 },
    boots: { sheet: 'items', x: 34, y: 80, w: 13, h: 11 },
    recall: { sheet: 'items', x: 48, y: 80, w: 12, h: 12 },
    recallArrow: { sheet: 'items', x: 0, y: 96, w: 10, h: 7 },
    recallIcon: { sheet: 'items', x: 12, y: 96, w: 5, h: 7 },
    magnet: { sheet: 'items', x: 20, y: 96, w: 12, h: 12 },
    cloak: { sheet: 'items', x: 34, y: 96, w: 12, h: 12 },
    giant: { sheet: 'items', x: 48, y: 96, w: 12, h: 12 },
    present: { sheet: 'items', x: 0, y: 112, w: 12, h: 12 },
    dynamite: { sheet: 'items', x: 14, y: 112, w: 13, h: 16 }, // a hot potato in its holder's hands
    crown: { sheet: 'crown', x: 0, y: 0, w: 11, h: 9 }, // of the leader of a match
    // At the bow: a glint as a shot is fully charged, a snap and a puff as it breaks, and a
    // pip as the bow is ready again
    ...Object.fromEntries(Object.values(SHOT_CUES).flat().map((name, column) => [name, cueFrame(column)])),
    // Around a player: corners that close in as a catch window opens, spread out at a miss, and
    // show as dots when it can catch again
    ...Object.fromEntries(Object.values(CATCH_CUES).flat().map((name, column) => [name, catchCueFrame(column)])),

    // What items show while they act
    mineLight: { sheet: 'items', x: 28, y: 112, w: 5, h: 5 },
    mineLightOff: { sheet: 'items', x: 34, y: 112, w: 5, h: 5 },
    bootWing: { sheet: 'items', x: 28, y: 118, w: 9, h: 8 }, // of the right foot
    recallMark: { sheet: 'items', x: 40, y: 112, w: 11, h: 10 },
    shieldBubble: { sheet: 'items', x: 0, y: 130, w: 36, h: 36 },
    magnetArcs: { sheet: 'items', x: 38, y: 130, w: 8, h: 20 }, // at the right side of a player
    // An open black hole, each turned an eighth further. The fifth would be the first again
    blackHoleCore0: { sheet: 'items', x: 0, y: 168, w: 16, h: 16 },
    blackHoleCore1: { sheet: 'items', x: 16, y: 168, w: 16, h: 16 },
    blackHoleCore2: { sheet: 'items', x: 32, y: 168, w: 16, h: 16 },
    blackHoleCore3: { sheet: 'items', x: 48, y: 168, w: 16, h: 16 },

    ...Object.fromEntries(tileFrames),
};

export class Sprites {
    constructor() {
        this.requested = false;
        this.images = {}; // loaded sheets by name
        this.loading = {}; // promises by sheet name, each resolved when its sheet loads
        this.tinted = new Map(); // canvases by frame name and colour
    }

    // Starts loading every sheet, once. The game does not wait for them:
    // whatever needs a sheet draws a plain shape until isLoaded() says it is there.
    load() {
        if (this.requested) return;
        this.requested = true;
        Object.entries(SHEETS).forEach(([sheet, file]) => {
            const image = new Image();
            this.loading[sheet] = new Promise(resolve => {
                image.onload = () => {
                    this.images[sheet] = image;
                    resolve();
                };
            });
            image.onerror = () => console.error(`Failed to load sprite sheet ${file}, drawing plain shapes instead`);
            image.src = new URL(`./sprites/${file}`, import.meta.url).href;
        });
    }

    // Resolves once the sheet has loaded, and never if it fails to. Starts loading
    whenLoaded(sheet) {
        this.load();
        return this.loading[sheet];
    }

    isLoaded(...sheets) {
        return sheets.every(sheet => sheet in this.images);
    }

    // Draws a frame of a loaded sheet with its top left corner at (x, y),
    // mirrored left to right if flip is set, multiplied by tint if given, and scale times
    // its usual size
    draw(canvasCtx, name, x, y, { flip = false, tint = null, scale = 1 } = {}) {
        const frame = FRAMES[name];
        const width = frame.w * ART_SCALE * scale;
        const height = frame.h * ART_SCALE * scale;

        canvasCtx.save();
        // Resizing a canvas turns smoothing back on, so this is set on every draw
        canvasCtx.imageSmoothingEnabled = false;
        if (flip) {
            canvasCtx.translate(2 * x + width, 0);
            canvasCtx.scale(-1, 1);
        }
        if (tint) {
            canvasCtx.drawImage(this.tintedFrame(name, tint), x, y, width, height);
        } else {
            canvasCtx.drawImage(this.images[frame.sheet], frame.x, frame.y, frame.w, frame.h, x, y, width, height);
        }
        canvasCtx.restore();
    }

    tintedFrame(name, tint) {
        const key = `${name} ${tint}`;
        if (!this.tinted.has(key)) {
            const { sheet, x, y, w, h } = FRAMES[name];
            const canvas = document.createElement('canvas');
            canvas.width = w;
            canvas.height = h;
            const ctx = canvas.getContext('2d');
            const drawFrame = () => ctx.drawImage(this.images[sheet], x, y, w, h, 0, 0, w, h);
            drawFrame();
            ctx.globalCompositeOperation = 'multiply';
            ctx.fillStyle = tint;
            ctx.fillRect(0, 0, w, h);
            // The fill also covered the transparent pixels: cut it back to the frame
            ctx.globalCompositeOperation = 'destination-in';
            drawFrame();
            this.tinted.set(key, canvas);
        }
        return this.tinted.get(key);
    }

    // Drops the cached tinted frames. The sheets stay loaded.
    reset() {
        this.tinted.clear();
    }
}

// The sheets, shared by everything that draws
export const sprites = new Sprites();

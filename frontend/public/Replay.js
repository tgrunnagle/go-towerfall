import { Constants } from './Constants.js';
import { isReducedMotion } from './KillEffects.js';
import { ART_SCALE } from './Sprites.js';

const PICTURE_INTERVAL_MS = 1000 / Constants.REPLAY_PICTURES_PER_SEC;
const PICTURES_MS = Constants.REPLAY_BEFORE_MS + Constants.REPLAY_AFTER_MS;
const MAX_PICTURES = Math.round(PICTURES_MS / PICTURE_INTERVAL_MS);

// The last pictures of the world as this client drew it, for the replay of a winning kill
export class Replay {
    constructor() {
        this.reset();
    }

    // Forgets every picture, and with them their canvases
    reset() {
        // Oldest first, each as {canvas, atMs}
        this.pictures = [];
        // Canvases without a picture, to draw the next ones on
        this.spareCanvases = [];
        // When the next picture is due
        this.dueMs = 0;
    }

    // Keeps what is on the canvas, which shows a room of width x height game pixels, unless
    // the last picture is too recent
    keep(canvas, timestamp, width, height) {
        // A frame can be a little early for a display as fast as the pictures
        if (timestamp < this.dueMs - PICTURE_INTERVAL_MS / 4 || isReducedMotion()) return;
        // From when this one was due, so that a faster display gets no fewer pictures
        this.dueMs = Math.max(this.dueMs, timestamp - PICTURE_INTERVAL_MS) + PICTURE_INTERVAL_MS;

        this.dropBefore(timestamp - PICTURES_MS);
        if (this.pictures.length >= MAX_PICTURES) this.dropOldest();
        const picture = this.spareCanvases.pop() ?? createPicture(width / ART_SCALE, height / ART_SCALE);
        picture.getContext('2d').drawImage(canvas, 0, 0, picture.width, picture.height);
        this.pictures.push({ canvas: picture, atMs: timestamp });
    }

    dropBefore(timeMs) {
        while (this.pictures[0]?.atMs <= timeMs) this.dropOldest();
    }

    dropOldest() {
        this.spareCanvases.push(this.pictures.shift().canvas);
    }
}

function createPicture(width, height) {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    // One pixel of the art becomes one of the picture
    canvas.getContext('2d').imageSmoothingEnabled = false;
    return canvas;
}

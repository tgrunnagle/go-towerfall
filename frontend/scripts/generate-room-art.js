// Draws the pixel art of the rooms into public/sprites/: a backdrop for each theme,
// and the sheet with the tiles of them all. The images are checked in; run
// `node scripts/generate-room-art.js` from frontend/ after changing this file.
const path = require('path');

const { BAYER, Picture, createRandom } = require('./pixel-art');
const { PLAY_TILE_ART, TILE_ART } = require('./room-tiles');
const { ROOM_THEMES } = require('../public/RoomThemes.js');

const OUT_DIR = path.join(__dirname, '../public/sprites');

// A room is 800x600 game pixels, 2 to an art pixel
const WIDTH = 400;
const HEIGHT = 300;

// Players, arrows, the aim line and some text are drawn right on the backdrop, and
// several of them are dark. Every backdrop colour has to be at least this bright (of 255).
const MIN_BRIGHTNESS = 160;

// Set for each theme before it is drawn, at the end of this file
let random, randomInt, pick;

// --------------------------------------------------------------------- shared

// Bands of colours dithered into each other down to the horizon, the last one below it
function drawGradient(p, horizon, colors) {
    for (let y = 0; y < p.height; y++) {
        const t = Math.min(y / horizon, 1) * (colors.length - 1);
        for (let x = 0; x < p.width; x++) {
            const next = t % 1 > (BAYER[y % 4][x % 4] + 0.5) / 16 ? 1 : 0;
            p.set(x, y, colors[Math.min(Math.floor(t) + next, colors.length - 1)]);
        }
    }
}

function drawDisc(p, cx, cy, r, color) {
    for (let y = -r; y <= r; y++) {
        const half = Math.round(Math.sqrt(r * r - y * y + r * 0.6));
        p.rect(cx - half, cy + y, half * 2 + 1, 1, color);
    }
}

// Puffs on a flat base at y
function drawCloud(p, x, y, width, { light, base, shade }) {
    const puffs = [];
    for (let i = 0; i < width; i += randomInt(5, 9)) {
        const middle = 1 - Math.abs(i / width - 0.5) * 2;
        puffs.push([x + i, Math.round(3 + middle * width * 0.14 + random() * 3)]);
    }
    const layer = (dx, dy, shrink, color) => puffs.forEach(([cx, r]) => {
        for (let j = -r; j + dy <= 0; j++) {
            const half = Math.round(Math.sqrt(r * r - j * j)) - shrink;
            if (half > 0) p.rect(cx - half + dx, y + j + dy, half * 2 + 1, 1, color);
        }
    });
    layer(0, 0, 0, light);
    layer(1, 3, 1, base);
    layer(2, 7, 2, shade);
}

// Land below an edge that wanders around base. Returns the height of the edge at x
function drawLand(p, base, waves, color, rim) {
    const phases = waves.map(() => random() * 7);
    const edge = (x) => Math.round(waves.reduce((sum, [size, length], i) => sum + size * Math.sin(x / length + phases[i]), base));
    for (let x = 0; x < p.width; x++) {
        p.rect(x, edge(x), 1, p.height - edge(x), color);
        p.rect(x, edge(x), 1, 2, rim);
    }
    return edge;
}

function drawTree(p, x, bottom, r, { light, base, trunk }) {
    p.rect(x - 1, bottom - r, 2, r, trunk);
    drawDisc(p, x, bottom - r * 2, r, base);
    drawDisc(p, x - Math.ceil(r / 4), bottom - r * 2 - Math.ceil(r / 4), Math.floor(r * 0.6), light);
}

// --------------------------------------------------------------------- meadow

function drawMeadow(p) {
    drawGradient(p, 200, ['#a8d7f3', '#bde1f5', '#d2ebf7', '#e7f5fa']);
    drawDisc(p, 322, 48, 20, '#fdf6d2');
    drawDisc(p, 322, 48, 15, '#fffbe6');
    const cloud = { light: '#ffffff', base: '#f3fafd', shade: '#dcecf5' };
    [[20, 62, 74], [150, 38, 50], [214, 92, 88], [330, 112, 62], [66, 126, 46]].forEach(([x, y, width]) => drawCloud(p, x, y, width, cloud));
    drawLand(p, 186, [[14, 37], [5, 13]], '#bcdcdc', '#cbe6e2');
    const far = drawLand(p, 206, [[9, 51], [3, 17]], '#b4dcb9', '#c8e8c4');
    for (let x = 6; x < WIDTH; x += randomInt(8, 22)) drawTree(p, x, far(x) + 3, randomInt(3, 5), { light: '#b2dbac', base: '#a2cfa2', trunk: '#b7b394' });

    // A windmill on the far hills
    const [mx, my] = [112, far(112) + 4];
    for (let j = 0; j < 30; j++) p.rect(mx - 4 - (j >> 3), my - 30 + j, 9 + (j >> 3) * 2, 1, '#eee5d0');
    for (let j = 0; j < 7; j++) p.rect(mx - j, my - 37 + j, j * 2 + 1, 1, '#dba99c');
    p.rect(mx - 1, my - 8, 4, 8, '#c9b296');
    for (let i = 2; i < 17; i++) {
        [[1, 1], [-1, 1], [1, -1], [-1, -1]].forEach(([dx, dy]) => p.rect(mx + dx * i, my - 28 + dy * i, 2, i > 5 ? 3 : 1, '#c5ab90'));
    }

    const near = drawLand(p, 236, [[10, 63], [2, 19]], '#a5d39a', '#bfe5ac');
    [24, 58, 178, 226, 288, 362, 386].forEach(x => drawTree(p, x, near(x) + 4, randomInt(8, 12), { light: '#a8d69b', base: '#92c48f', trunk: '#b5a283' }));
    const front = drawLand(p, 268, [[5, 47], [2, 11]], '#98ca8c', '#b4dea0');
    for (let i = 0; i < 150; i++) { // grass and flowers
        const x = randomInt(0, WIDTH - 1);
        p.rect(x, randomInt(front(x) + 4, HEIGHT - 1), 1, 2, pick(['#b4dea0', '#b4dea0', '#fdf3c0', '#f7c9d0']));
    }
}

// --------------------------------------------------------------------- desert

function drawPyramid(p, cx, bottom, height) {
    for (let j = 0; j < height; j++) {
        const half = Math.round(j * 1.15);
        const ridge = cx + Math.round(j * 0.25);
        const seam = j % 6 === 5;
        p.rect(cx - half, bottom - height + j, ridge - cx + half, 1, seam ? '#eccb95' : '#f5daa9');
        p.rect(ridge, bottom - height + j, cx + half - ridge, 1, seam ? '#d3ac79' : '#dfba86');
    }
}

function drawCactus(p, x, bottom, height, light, base) {
    const limb = (i, j, w, h) => {
        p.rect(i, j, w, h, base);
        p.rect(i, j, 1, h, light);
    };
    const middle = bottom - Math.round(height * 0.5);
    limb(x - 2, bottom - height, 5, height);
    limb(x - 8, middle - 8, 3, 9);
    p.rect(x - 8, middle, 7, 3, base);
    limb(x + 6, middle - 12, 3, 9);
    p.rect(x + 3, middle - 4, 6, 3, base);
}

function drawDesert(p) {
    drawGradient(p, 210, ['#f8cf9f', '#fad9ab', '#fce3bb', '#fdedcf', '#fef5e0']);
    drawDisc(p, 92, 70, 30, '#fde9c0');
    drawDisc(p, 92, 70, 23, '#fff5d8');
    const cloud = { light: '#fff6e4', base: '#fdecd0', shade: '#f8dcb8' };
    [[190, 44, 70], [300, 78, 60], [10, 112, 54]].forEach(([x, y, width]) => drawCloud(p, x, y, width, cloud));

    // Flat-topped rocks on the horizon
    [[18, 44, 34], [66, 26, 22], [350, 52, 40]].forEach(([x, width, height]) => {
        for (let j = 0; j < height + 20; j++) {
            const out = j < 8 ? 0 : Math.round((j - 8) * 0.35);
            p.rect(x - out, 196 - height + j, width + out * 2, 1, j % 9 < 2 ? '#e8b893' : '#efc4a0');
            p.rect(x + width - 6, 196 - height + j, 6 + out, 1, '#e0ae8b');
        }
    });
    drawPyramid(p, 262, 222, 108);
    drawPyramid(p, 172, 222, 66);
    drawPyramid(p, 326, 222, 48);
    drawLand(p, 212, [[6, 41], [2, 15]], '#f3d39c', '#fbe4b6');
    const middle = drawLand(p, 236, [[12, 57], [3, 21]], '#ecc68b', '#f8dca6');

    // The ruin of a colonnade: two columns still carry their beam
    const top = middle(70) - 40;
    [[60, 0], [80, 0], [100, 16], [120, 4], [140, 26]].forEach(([x, broken]) => {
        const bottom = middle(x) + 6;
        const height = bottom - top - broken;
        p.rect(x - 4, bottom - height, 9, height, '#ecd2a4');
        p.rect(x - 4, bottom - height, 2, height, '#f8e6c2');
        p.rect(x + 3, bottom - height, 2, height, '#d3b182');
        for (let j = 8; j < height; j += 9) p.rect(x - 4, bottom - height + j, 9, 1, '#d3b182');
    });
    p.rect(52, top - 5, 38, 6, '#ecd2a4');
    p.rect(52, top - 5, 38, 1, '#f8e6c2');
    p.rect(52, top, 38, 1, '#d3b182');

    [[214, 26], [366, 34], [22, 24]].forEach(([x, height]) => drawCactus(p, x, middle(x) + 8, height, '#c3cf9c', '#adbd8b'));
    const front = drawLand(p, 270, [[8, 71], [2, 23]], '#e3b97c', '#f3d298');
    for (let y = 0; y < 4; y++) { // ripples in the sand
        for (let x = 0; x < WIDTH; x++) {
            if ((x + y * 37) % 60 < 42) p.set(x, front(x) + 8 + y * 6 + Math.round(Math.sin(x / 9 + y) * 1.5), '#eec88c');
        }
    }
}

// --------------------------------------------------------------------- castle

function drawArchedWindow(p, cx, top, half, height) {
    const fill = (grow, colorAt) => {
        const r = half + grow;
        for (let j = 0; j < height + grow * 2; j++) {
            const reach = j < r * 1.3 ? Math.round(r * Math.sqrt(1 - (1 - j / (r * 1.3)) ** 2)) : r;
            for (let i = -reach; i <= reach; i++) p.set(cx + i, top - grow + j, colorAt(i, j));
        }
    };
    fill(5, () => '#bdb6cf');
    fill(3, () => '#efecf5');
    fill(0, (i, j) => {
        if (i === 0 || j % 22 === 21) return '#b5aec8';
        if ((i + j + 110) % 11 === 0 || (j - i + 110) % 11 === 0) return '#c6d3e6';
        return j < height * 0.4 ? '#cfe7f7' : j < height * 0.7 ? '#e2f0f6' : '#f9ecd2';
    });
    p.rect(cx - half - 8, top + height + 3, half * 2 + 17, 4, '#efecf5');
    p.rect(cx - half - 8, top + height + 7, half * 2 + 17, 2, '#b5aec8');
}

function drawPillar(p, cx, [cloth, fold, trim]) {
    p.rect(cx - 11, 0, 23, HEIGHT, '#cfc9dc');
    p.rect(cx - 11, 0, 3, HEIGHT, '#ebe8f2');
    p.rect(cx - 4, 0, 2, HEIGHT, '#ddd9e7');
    p.rect(cx + 3, 0, 2, HEIGHT, '#c2bbd1');
    p.rect(cx + 9, 0, 3, HEIGHT, '#b8b0c9');
    [[34, 8], [252, 12]].forEach(([y, h]) => {
        p.rect(cx - 15, y, 31, h, '#e0dce9');
        p.rect(cx - 15, y, 31, 2, '#f1eff6');
        p.rect(cx - 15, y + h - 2, 31, 2, '#b8b0c9');
    });

    // A banner with a tower on it
    for (let x = -9; x <= 9; x++) {
        const length = 76 + Math.abs(x);
        p.rect(cx + x, 62, 1, length, Math.abs(x) > 7 ? trim : (x + 12) % 6 < 2 ? fold : cloth);
        p.rect(cx + x, 62 + length - 3, 1, 3, trim);
    }
    p.rect(cx - 11, 60, 23, 3, '#d8bd8c');
    p.stamp(cx - 4, 86, [
        '##.###.##',
        '#########',
        '.#######.',
        '..##.##..',
        '..#...#..',
        '..##.##..',
        '..#####..',
        '..#####..',
        '.#######.',
        '#########',
    ], { '#': trim });
}

function drawCastleHall(p) {
    p.rect(0, 0, WIDTH, HEIGHT, '#d8d4e2');
    for (let row = 0; row < HEIGHT / 10; row++) {
        const y = row * 10;
        p.rect(0, y + 9, WIDTH, 1, '#c9c3d6');
        for (let x = row % 2 ? -10 : 0; x < WIDTH; x += 20) {
            const tone = random();
            p.rect(x, y, 19, 9, tone < 0.14 ? '#e0dde9' : tone > 0.86 ? '#d0cbdc' : '#d8d4e2');
            p.rect(x + 19, y, 1, 10, '#c9c3d6');
        }
    }
    [50, 150, 250, 350].forEach(cx => drawArchedWindow(p, cx, 62, 19, 112));
    for (let y = 188; y < 262; y++) { // light that falls through the windows
        for (let x = 0; x < WIDTH; x++) {
            const across = (x - (y - 188) * 0.45 - 31 + 100) % 100;
            if (across < 38 && BAYER[y % 4][x % 4] < 6) p.set(x, y, '#f5eedd');
        }
    }
    const [red, blue] = [['#e6b0b4', '#d99fa6', '#ecd9a4'], ['#a9bfe0', '#9bb0d4', '#ecd9a4']];
    [0, 100, 200, 300, 400].forEach((cx, i) => drawPillar(p, cx, i % 2 ? blue : red));

    // Arches from pillar to pillar carry the ceiling
    for (let x = 0; x < WIDTH; x++) {
        const height = Math.round(30 - 28 * Math.sqrt(1 - ((x % 100 - 50) / 50) ** 2));
        p.rect(x, 0, 1, height, '#cfc9dc');
        p.rect(x, height, 1, 3, '#efecf5');
        p.rect(x, height + 3, 1, 1, '#b8b0c9');
    }
    for (let y = 264; y < HEIGHT; y++) { // a chequered floor, wider towards the front
        const depth = (y - 258) / 42;
        for (let x = 0; x < WIDTH; x++) {
            const tile = Math.floor((x - WIDTH / 2) / (46 * (0.45 + depth * 0.55)) + 100) + Math.floor(Math.sqrt(depth) * 5);
            p.set(x, y, tile % 2 ? '#cdc6da' : '#e3dfeb');
        }
    }
    p.rect(0, 262, WIDTH, 2, '#b8b0c9');
}

// ------------------------------------------------------------------------ sky

// An island hanging in the air, its grass at y
function drawIsland(p, cx, y, half, { grass, rim, rock, shade }) {
    for (let i = -half; i <= half; i++) {
        const part = 1 - (i / half) ** 2;
        const depth = Math.round(part * half * 0.75 + (Math.sin(i * 1.3) + Math.sin(i * 0.6)) * part * 3);
        p.rect(cx + i, y, 1, depth + 2, i > half * 0.3 ? shade : rock);
        p.rect(cx + i, y, 1, 3 + (Math.abs(i) % 3), grass);
        p.rect(cx + i, y, 1, 1, rim);
    }
}

function drawSky(p) {
    drawGradient(p, HEIGHT, ['#c3cdf5', '#d3d2f5', '#e6d4f0', '#f5d7e6', '#fbe0de', '#fdebd8', '#fef4e2']);
    for (let i = 0; i < 60; i++) p.set(randomInt(0, WIDTH - 1), Math.floor(random() ** 2 * 120), '#ffffff');
    drawDisc(p, 200, 196, 34, '#fff3d4');
    drawDisc(p, 200, 196, 27, '#fffae8');
    const far = { light: '#fdf3f8', base: '#f7e6f0', shade: '#ecd6e8' };
    const near = { light: '#ffffff', base: '#fbf2f8', shade: '#eedcec' };
    [[30, 78, 60], [270, 58, 80], [128, 120, 54], [340, 148, 50], [8, 168, 66]].forEach(([x, y, width]) => drawCloud(p, x, y, width, far));
    const distant = { grass: '#bfdccf', rim: '#d5ecdf', rock: '#dcc5d6', shade: '#cfb6cc' };
    drawIsland(p, 66, 112, 20, distant);
    drawIsland(p, 356, 96, 15, distant);
    drawIsland(p, 236, 84, 11, distant);
    const close = { grass: '#a6d3c0', rim: '#c6ebd8', rock: '#d2b5c6', shade: '#c1a3ba' };
    drawIsland(p, 306, 176, 40, close);
    drawIsland(p, 104, 204, 30, close);

    // A temple on the one, trees on the other, and a waterfall from each
    p.rect(284, 171, 44, 5, '#eee6f2');
    [287, 296, 305, 314, 322].forEach(x => {
        p.rect(x, 150, 4, 21, '#f8f3fa');
        p.rect(x + 3, 150, 1, 21, '#d6c9de');
    });
    p.rect(283, 146, 46, 4, '#f8f3fa');
    for (let j = 0; j < 9; j++) p.rect(306 - Math.round(j * 2.5), 137 + j, Math.round(j * 5) + 1, 1, j < 2 ? '#f8f3fa' : '#e6dbec');
    [84, 95, 120].forEach((x, i) => drawTree(p, x, 206, 6 + i, { light: '#f8d3e0', base: '#eebfd2', trunk: '#c9acb4' }));
    [[334, 178, 70], [112, 206, 56]].forEach(([x, y, length]) => {
        for (let j = 0; j < length; j++) {
            for (let i = 0; i < 6; i++) {
                if (BAYER[j % 4][i % 4] < (j / length - 0.6) * 40) continue; // thins out into spray
                p.set(x + i, y + j, (i * 3 + j) % 7 < 2 ? '#ffffff' : '#d8ecf8');
            }
        }
    });

    // A sea of clouds
    [[246, far], [266, near], [290, near]].forEach(([y, colors]) => {
        for (let x = -20; x < WIDTH + 20; x += randomInt(34, 56)) drawCloud(p, x, y + randomInt(-4, 4), randomInt(54, 84), colors);
        p.rect(0, y, WIDTH, HEIGHT - y, colors.base);
    });
}

// --------------------------------------------------------------------- cavern

// Rock with spikes on its edge: down from a ceiling (direction 1), or up from a floor (-1)
function drawSpikes(p, edge, direction, [min, max], color, lit) {
    for (let x = -5; x < WIDTH + 10; x += randomInt(9, 26)) {
        const length = randomInt(min, max);
        const half = Math.round(length * 0.16) + 2;
        for (let j = 0; j < length; j++) {
            const reach = Math.round(half * (1 - j / length) ** 1.4);
            const y = edge + j * direction;
            p.rect(x - reach, y, reach * 2 + 1, 1, color);
            p.rect(x - reach, y, Math.max(1, reach >> 1), 1, lit);
        }
    }
    if (direction > 0) p.rect(0, 0, WIDTH, edge + 1, color);
    else p.rect(0, edge, WIDTH, HEIGHT - edge, color);
}

// A crystal standing at (x, bottom), its tip lean pixels to the side
function drawCrystal(p, x, bottom, half, height, lean, [light, base, shade]) {
    for (let j = 0; j < height; j++) {
        const reach = j < half * 1.5 ? Math.round(j / 1.5) : half;
        const cx = x + Math.round(lean * (1 - j / height));
        p.rect(cx - reach, bottom - height + j, reach * 2 + 1, 1, base);
        p.rect(cx - reach, bottom - height + j, Math.max(1, Math.round(reach * 0.7)), 1, light);
        p.rect(cx + Math.ceil(reach / 2), bottom - height + j, Math.floor(reach / 2) + 1, 1, shade);
    }
}

function drawCavern(p) {
    drawGradient(p, HEIGHT, ['#bdd5d8', '#cbe1e1', '#dcefeb', '#e6f5ee', '#d5ebe8']);
    drawSpikes(p, 26, 1, [30, 88], '#c3dadb', '#cfe4e3');
    drawSpikes(p, 244, -1, [24, 70], '#c0d8d9', '#cde3e2');

    // A lake, with the light of the cave on it
    p.rect(0, 236, WIDTH, 64, '#c4e6e6');
    for (let i = 0; i < 130; i++) p.rect(randomInt(0, WIDTH), randomInt(238, 284), randomInt(4, 18), 1, pick(['#def5f0', '#b4d9dd', '#eafaf4']));

    const violet = ['#e6d6f6', '#cfb8ea', '#b79fd9'];
    const blue = ['#d3ecfa', '#addaf0', '#96c3df'];
    [
        [58, 252, 6, 52, -9, violet], [72, 254, 8, 74, 3, violet], [88, 254, 5, 38, 10, violet],
        [300, 250, 5, 36, -8, blue], [314, 252, 8, 60, -2, blue], [331, 252, 6, 46, 9, blue],
        [196, 246, 4, 26, -5, violet], [206, 247, 5, 36, 4, blue],
    ].forEach(crystal => drawCrystal(p, ...crystal));

    drawSpikes(p, 12, 1, [12, 52], '#aecacd', '#bdd6d7');
    const shore = drawLand(p, 278, [[9, 33], [3, 9]], '#a9c6c9', '#bfd9da');
    for (let x = 4; x < WIDTH; x += randomInt(14, 40)) { // mushrooms
        const height = randomInt(4, 10);
        const y = shore(x) - height;
        p.rect(x, y, 2, height + 2, '#e3ebe4');
        p.rect(x - 3, y - 1, 8, 2, '#dcb9d6');
        p.rect(x - 2, y - 3, 6, 2, '#ecd0e6');
    }
    for (let i = 0; i < 70; i++) { // glow-worms
        const [x, y] = [randomInt(0, WIDTH - 1), randomInt(6, 200)];
        p.set(x, y, '#fbfde0');
        if (i % 3 === 0) [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([dx, dy]) => p.set(x + dx, y + dy, '#eef8dc'));
    }
}

// ---------------------------------------------------------------------- frost

function drawPeak(p, cx, bottom, height, { snow, light, shade }) {
    for (let j = 0; j < height; j++) {
        const half = Math.round(j * 0.8 + (j % 6 > 3 ? 1 : 0));
        const ridge = cx + Math.round(Math.sin(j / 5) * 2 + j * 0.08);
        const y = bottom - height + j;
        for (let x = cx - half; x < cx + half; x++) {
            const capped = j < height * 0.34 + ((x * 5 + 1300) % 13) * 0.9; // the snow ends in a ragged edge
            if (x < ridge) p.set(x, y, capped ? snow : light);
            else p.set(x, y, capped ? '#dde8f7' : shade);
        }
    }
}

function drawSnowyPine(p, x, bottom, height) {
    for (let j = 0; j < height; j++) {
        const tier = j % 8;
        const half = Math.round(j * 0.2 + tier * 0.55);
        const y = bottom - height + j;
        p.rect(x - half, y, half * 2 + 1, 1, tier < 3 ? '#f7fbff' : '#a9c3d3');
        if (tier >= 3) p.rect(x + Math.ceil(half * 0.3), y, Math.ceil(half * 0.7), 1, '#9ab5c9');
    }
    p.rect(x - 1, bottom, 3, 4, '#b7a9a6');
}

function drawFrost(p) {
    drawGradient(p, 220, ['#b3c9ee', '#c2d5f2', '#d3e2f6', '#e5eefa', '#f3f7fd']);
    for (let x = 0; x < WIDTH; x++) { // northern lights
        [['#c3efe0', 46, 0], ['#d9d3f6', 74, 2]].forEach(([color, base, phase]) => {
            const y = Math.round(base + Math.sin(x / 38 + phase) * 14 + Math.sin(x / 13) * 4);
            for (let j = 0; j < 34; j++) if (BAYER[(y - j + 64) % 4][x % 4] < 15 - j * 0.45) p.set(x, y - j, color);
        });
    }
    const far = { snow: '#f6faff', light: '#cfdcf0', shade: '#c0cfe8' };
    [[40, 96], [118, 74], [196, 112], [280, 84], [352, 118]].forEach(([x, height]) => drawPeak(p, x, 222, height, far));
    const near = { snow: '#ffffff', light: '#c0d1ea', shade: '#aec2e0' };
    [[84, 74], [246, 88], [392, 78], [-6, 66]].forEach(([x, height]) => drawPeak(p, x, 236, height, near));
    const slope = drawLand(p, 226, [[7, 49], [3, 17]], '#e3ecf9', '#f8fbff');
    for (let x = 4; x < WIDTH; x += randomInt(10, 26)) drawSnowyPine(p, x, slope(x) + 4, randomInt(14, 24));
    const front = drawLand(p, 254, [[8, 61], [2, 15]], '#eef4fc', '#ffffff');
    [16, 44, 132, 164, 262, 340, 374].forEach(x => drawSnowyPine(p, x, front(x) + 10, randomInt(34, 52)));

    // A cabin with its lights on
    const [cx, cy] = [212, front(212) + 12];
    p.rect(cx + 8, cy - 36, 5, 12, '#c4b5b5');
    p.rect(cx - 16, cy - 16, 32, 16, '#cdb3a2');
    for (let j = 2; j < 16; j += 4) p.rect(cx - 16, cy - 16 + j, 32, 1, '#bda08f');
    for (let j = 0; j < 14; j++) p.rect(cx - 5 - j, cy - 30 + j, 10 + j * 2, 1, j > 11 ? '#c9d8ea' : '#ffffff');
    p.rect(cx - 11, cy - 11, 7, 6, '#ffe9a6');
    p.rect(cx + 2, cy - 11, 7, 11, '#bfa191');

    drawLand(p, 282, [[4, 37], [2, 11]], '#dde8f7', '#f8fbff');
    for (let i = 0; i < 170; i++) { // falling snow
        const size = i % 5 === 0 ? 2 : 1;
        p.rect(randomInt(0, WIDTH - 1), randomInt(0, HEIGHT - 1), size, size, '#ffffff');
    }
}

// ---------------------------------------------------------------------- cloud

// A rainbow: arcs of colours from the outside in, around (cx, cy), its outer edge r away,
// each band dithered a little into the next and the sky
function drawRainbow(p, cx, cy, r, band, colors) {
    for (let y = Math.max(0, cy - r - 1); y <= cy; y++) {
        for (let x = cx - r - 1; x <= cx + r + 1; x++) {
            const depth = r - Math.hypot(x - cx, y - cy);
            if (depth < 0 || depth >= band * colors.length) continue;
            const t = depth / band;
            const i = Math.floor(t);
            const edge = t - i < 0.2 && BAYER[y % 4][x % 4] < 6;
            if (i === 0 && edge) continue; // the outer edge fades into the sky
            p.set(x, y, colors[edge ? i - 1 : i]);
        }
    }
}

// Long, soft clouds without an outline, close to the sky, so that they never pass for the
// clouds a player can stand on
function drawWisp(p, x, y, width, { light, base }) {
    for (let j = 0; j < 5; j++) {
        const reach = Math.round(width * (0.5 - Math.abs(j - 2) * 0.12));
        const shift = Math.round(Math.sin(j * 1.7) * 6);
        for (let i = -reach; i <= reach; i++) {
            if (Math.abs(i) > reach - 4 && BAYER[(y + j) % 4][(x + i + 64) % 4] < 8) continue;
            p.set(x + shift + i, y + j, j < 2 ? light : base);
        }
    }
}

// A castle of towers and walls, its gate at (cx, bottom)
function drawSkyCastle(p, cx, bottom, { wall, lit, shade, roof, roofShade, window, flag }) {
    const tower = (x, top, half, roofHeight) => {
        p.rect(x - half, top, half * 2 + 1, bottom - top, wall);
        p.rect(x - half, top, 2, bottom - top, lit);
        p.rect(x + half - 1, top, 2, bottom - top, shade);
        for (let j = 0; j < roofHeight; j++) {
            const reach = Math.round((half + 2) * (j / roofHeight));
            p.rect(x - reach, top - roofHeight + j, reach + 1, 1, roof);
            p.rect(x + 1, top - roofHeight + j, reach, 1, roofShade);
        }
        p.rect(x, top - roofHeight - 6, 1, 6, shade);
        p.rect(x + 1, top - roofHeight - 6, 4, 3, flag);
        for (let y = top + 8; y < bottom - 8; y += 14) p.rect(x - 1, y, 3, 5, window);
    };
    // Walls with battlements between the towers
    p.rect(cx - 52, bottom - 30, 105, 30, wall);
    for (let x = cx - 52; x < cx + 53; x += 6) p.rect(x, bottom - 34, 3, 4, wall);
    p.rect(cx - 52, bottom - 30, 105, 1, lit);
    for (let j = 0; j < 18; j++) { // the gate
        const reach = j < 6 ? Math.round(Math.sqrt(36 - (6 - j) ** 2)) : 6;
        p.rect(cx - reach, bottom - 18 + j, reach * 2 + 1, 1, window);
    }
    tower(cx - 52, bottom - 62, 7, 16);
    tower(cx + 52, bottom - 62, 7, 16);
    tower(cx - 24, bottom - 80, 8, 20);
    tower(cx + 24, bottom - 80, 8, 20);
    tower(cx, bottom - 108, 11, 26);
}

function drawCloudCastle(p) {
    drawGradient(p, HEIGHT, ['#a4d0f3', '#b2d8f5', '#c1e0f7', '#d0e8f9', '#def0fb', '#ebf6fd']);
    drawDisc(p, 58, 46, 20, '#fdf6d6');
    drawDisc(p, 58, 46, 14, '#fffcec');
    drawRainbow(p, 200, 268, 196, 7, ['#f6b9bd', '#f9cfa8', '#fbe8a6', '#c9e9b6', '#b5d6f4', '#cfc2ee']);

    const wisp = { light: '#eef6fd', base: '#dfedfa' };
    [[96, 30, 70], [300, 22, 90], [210, 64, 60], [30, 98, 56], [364, 86, 50]].forEach(([x, y, width]) => drawWisp(p, x, y, width, wisp));

    // A castle far off on a bank of clouds, under the rainbow
    drawSkyCastle(p, 200, 218, {
        wall: '#e4e6f6', lit: '#f3f4fc', shade: '#ccd1ec', roof: '#c4d2f1', roofShade: '#b1c2ea',
        window: '#bccaea', flag: '#f3c9d4',
    });
    const bank = { light: '#f3f8fe', base: '#e7f0fb', shade: '#d9e7f7' };
    [[200, 0.4], [214, 0.8], [232, 1]].forEach(([y, share]) => {
        for (let x = -20; x < WIDTH + 20; x += randomInt(30, 50)) {
            if (random() < share) drawCloud(p, x, y + randomInt(-4, 4), randomInt(50, 80), bank);
        }
    });
    p.rect(0, 232, WIDTH, HEIGHT - 232, bank.base);
    [[248, 70], [264, 50], [284, 60]].forEach(([y, length]) => { // streaks of light on the bank below
        for (let x = randomInt(0, 40); x < WIDTH; x += randomInt(length, length * 2)) {
            drawWisp(p, x, y, randomInt(30, 60), { light: bank.light, base: bank.light });
        }
    });
    for (let i = 0; i < 40; i++) { // sparkles
        const [x, y] = [randomInt(2, WIDTH - 3), randomInt(2, 190)];
        p.set(x, y, '#ffffff');
        if (i % 4 === 0) [[1, 0], [-1, 0], [0, 1], [0, -1]].forEach(([dx, dy]) => p.set(x + dx, y + dy, '#f4f9ff'));
    }
}

// ---------------------------------------------------------------------- files

function checkBrightness(p, theme) {
    for (let i = 0; i < p.data.length; i += 4) {
        const [r, g, b] = p.data.subarray(i, i + 3);
        if (r * 0.299 + g * 0.587 + b * 0.114 < MIN_BRIGHTNESS) {
            throw new Error(`${theme}: rgb(${r}, ${g}, ${b}) is too dark for a backdrop`);
        }
    }
}

// The columns of a theme's own tiles in the sheet: the entries of TILES in public/Sprites.js
// before JumpPad, which are fills, tops, plants, hang and the four cells of a crumbling platform
const THEME_TILE_COLUMNS = 12;

// The sheet of tiles: a row per theme, with the columns of TILES in public/Sprites.js. The
// last columns of every row are the same tiles of the cells in play
function drawTiles() {
    const size = 10;
    const themes = Object.keys(ROOM_THEMES);
    const p = new Picture((THEME_TILE_COLUMNS + PLAY_TILE_ART.tiles.length) * size, themes.length * size);
    themes.forEach((theme, row) => {
        const { colors, fills, tops, plants, hang, crumbles } = TILE_ART[theme];
        const onFill = (top) => fills[0].map((line, y) => [...line].map((c, x) => {
            const over = top[y]?.[x] ?? '.';
            return over === '.' ? c : over;
        }).join(''));
        const onFloor = (plant) => [...Array(size - plant.length).fill(''), ...plant];
        const [top0, top1] = tops.map(onFill);
        const crumbleCells = crumbles ? [crumbles.left, ...crumbles.middles, crumbles.right] : [top0, top0, top1, top1];
        [...fills, top0, top1, ...plants.map(onFloor), hang, ...crumbleCells].forEach((rows, column) => {
            p.stamp(column * size, row * size, rows, colors);
        });
        PLAY_TILE_ART.tiles.forEach((rows, i) => p.stamp((THEME_TILE_COLUMNS + i) * size, row * size, rows, PLAY_TILE_ART.colors));
    });
    p.save(path.join(OUT_DIR, 'tiles.png'));
}

const BACKDROPS = {
    meadow: drawMeadow,
    desert: drawDesert,
    castle: drawCastleHall,
    sky: drawSky,
    cavern: drawCavern,
    frost: drawFrost,
    cloud: drawCloudCastle,
};

Object.keys(ROOM_THEMES).forEach((theme, i) => {
    // Seeded for each theme, so that changing one leaves the others as they are
    ({ random, randomInt, pick } = createRandom(100 + i));
    const p = new Picture(WIDTH, HEIGHT);
    BACKDROPS[theme](p);
    checkBrightness(p, theme);
    p.save(path.join(OUT_DIR, `backdrop-${theme}.png`));
});
drawTiles();

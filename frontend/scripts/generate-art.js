// Draws the castle-themed pixel art of the pages into src/assets/. The images are
// checked in; run `node scripts/generate-art.js` from frontend/ after changing this file.
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const OUT_DIR = path.join(__dirname, '../src/assets');

// The same picture on every run
let seed = 7;
const random = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
};
const randomInt = (min, max) => min + Math.floor(random() * (max - min + 1));
const pick = (list) => list[randomInt(0, list.length - 1)];

const rgb = (hex) => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));

class Picture {
    constructor(width, height) {
        this.width = width;
        this.height = height;
        this.data = Buffer.alloc(width * height * 4);
    }

    set(x, y, color) {
        if (x < 0 || y < 0 || x >= this.width || y >= this.height) return;
        this.data.set([...rgb(color), 255], (y * this.width + x) * 4);
    }

    rect(x, y, w, h, color) {
        for (let j = y; j < y + h; j++) for (let i = x; i < x + w; i++) this.set(i, j, color);
    }

    // Rows of text, one character per pixel. Characters missing from colors stay clear
    stamp(x, y, rows, colors) {
        rows.forEach((row, j) => [...row].forEach((c, i) => {
            if (colors[c]) this.set(x + i, y + j, colors[c]);
        }));
    }

    save(name) {
        const chunk = (type, body) => {
            const typed = Buffer.concat([Buffer.from(type), body]);
            const out = Buffer.alloc(typed.length + 8);
            out.writeUInt32BE(body.length, 0);
            typed.copy(out, 4);
            out.writeUInt32BE(zlib.crc32(typed), typed.length + 4);
            return out;
        };
        const header = Buffer.alloc(13);
        header.writeUInt32BE(this.width, 0);
        header.writeUInt32BE(this.height, 4);
        header.set([8, 6, 0, 0, 0], 8); // 8 bits per channel, RGBA
        const stride = this.width * 4;
        const rows = [];
        for (let y = 0; y < this.height; y++) {
            rows.push(Buffer.from([0]), this.data.subarray(y * stride, (y + 1) * stride));
        }
        fs.writeFileSync(path.join(OUT_DIR, name), Buffer.concat([
            Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
            chunk('IHDR', header),
            chunk('IDAT', zlib.deflateSync(Buffer.concat(rows), { level: 9 })),
            chunk('IEND', Buffer.alloc(0)),
        ]));
    }
}

const BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

// ---------------------------------------------------------------- landing page

const STONE = { light: '#8d84a3', base: '#6d6587', dark: '#554e70', shade: '#423c5b', line: '#4b4566' };
const FAR_STONE = { light: '#6f6288', base: '#5c5078', dark: '#4d4269', shade: '#40365c', line: '#4d4269' };

function drawSky(p, horizon) {
    const colors = ['#1a1735', '#241d45', '#332556', '#4a2f66', '#6b3a70', '#944a72', '#bf5f6c', '#e0825f', '#f3ac62'];
    for (let y = 0; y < p.height; y++) {
        const t = Math.min(y / horizon, 1) * (colors.length - 1);
        for (let x = 0; x < p.width; x++) {
            const up = t % 1 > (BAYER[y % 4][x % 4] + 0.5) / 16 ? 1 : 0;
            p.set(x, y, colors[Math.min(Math.floor(t) + up, colors.length - 1)]);
        }
    }
    for (let i = 0; i < 130; i++) {
        p.set(randomInt(0, p.width - 1), Math.floor(random() ** 1.5 * horizon * 0.6), pick(['#fdf3d0', '#b9a8d6', '#8a78b5']));
    }
}

function drawMoon(p, cx, cy, r) {
    for (let y = -r; y <= r; y++) {
        for (let x = -r; x <= r; x++) {
            if (x * x + y * y > r * r + r * 0.6) continue;
            p.set(cx + x, cy + y, (x - 4) ** 2 + (y - 3) ** 2 > r * r * 1.05 ? '#fff8dc' : '#f4e3b2');
        }
    }
    [[-5, -4, 4, 3], [3, 2, 5, 4], [-3, 7, 3, 2], [6, -7, 2, 2]].forEach(([x, y, w, h]) => p.rect(cx + x, cy + y, w, h, '#dcc592'));
}

function drawCloud(p, x, y, length, light, dark) {
    [[0, 0, 1], [0.12, -2, 0.7], [0.3, -4, 0.35]].forEach(([start, dy, part]) => {
        p.rect(x + Math.round(start * length), y + dy, Math.round(part * length), 2, light);
    });
    p.rect(x + Math.round(length * 0.15), y + 2, Math.round(length * 0.65), 1, dark);
}

// A silhouette whose top edge wanders around base
function drawRidge(p, base, waves, color, rim) {
    const phases = waves.map(() => random() * 7);
    for (let x = 0; x < p.width; x++) {
        const y = Math.round(waves.reduce((sum, [size, length], i) => sum + size * Math.sin(x / length + phases[i]), base));
        p.rect(x, y, 1, p.height - y, color);
        p.set(x, y, rim);
    }
}

function drawMountains(p, base, height, color, lit) {
    for (let x = -30; x < p.width + 30; x += randomInt(38, 62)) {
        const h = randomInt(Math.round(height * 0.5), height);
        for (let j = 0; j < h; j++) {
            const half = Math.round(j * 0.85 + (j % 5 === 0 ? 1 : 0));
            p.rect(x - half, base - h + j, half * 2 + 1, 1, color);
            p.rect(x - half, base - h + j, Math.max(1, Math.round(half * 0.5 - (j % 7))), 1, lit);
        }
    }
    p.rect(0, base, p.width, p.height - base, color);
}

function drawMasonry(p, x, y, w, h, stone) {
    for (let j = 0; j < h; j++) {
        for (let i = 0; i < w; i++) {
            const part = i / w;
            p.set(x + i, y + j, part < 0.14 ? stone.light : part > 0.82 ? stone.shade : part > 0.6 ? stone.dark : stone.base);
        }
    }
    for (let n = 0; n < (w * h) / 55; n++) { // a few visible bricks
        const i = x + randomInt(1, Math.max(1, w - 6));
        const j = y + 1 + randomInt(0, Math.floor(Math.max(h - 4, 0) / 4)) * 4;
        p.rect(i, j, 4, 1, stone.line);
        p.set(i + 4, j - 1, stone.line);
    }
}

function drawBattlements(p, x, y, w, stone) {
    p.rect(x - 2, y, w + 4, 4, stone.base);
    p.rect(x - 2, y, w + 4, 1, stone.light);
    p.rect(x - 2, y + 4, w + 4, 1, stone.shade);
    for (let i = x - 2; i < x + w + 2; i += 6) {
        const size = Math.min(4, x + w + 2 - i);
        p.rect(i, y - 4, size, 4, stone.base);
        p.rect(i, y - 4, size, 1, stone.light);
        p.rect(i + size - 1, y - 3, 1, 3, stone.dark);
    }
}

function drawRoof(p, cx, bottom, half, height) {
    for (let j = 0; j < height; j++) {
        const reach = Math.round(((j + 1) / height) * half);
        for (let i = -reach; i <= reach; i++) {
            const part = i / (reach || 1);
            const row = (j + (i & 2 ? 2 : 0)) % 5 === 0;
            p.set(cx + i, bottom - height + j, part < -0.5 ? (row ? '#a83a4a' : '#c94f55') : part > 0.45 ? '#5c1f3a' : (row ? '#70263f' : '#8c2f45'));
        }
    }
    p.rect(cx - half, bottom, half * 2 + 1, 1, '#3d1730');
}

function drawFlag(p, x, y, color, shade) {
    p.rect(x, y, 1, 14, '#2c2440');
    p.set(x, y - 1, '#ffd23e');
    p.rect(x + 1, y + 1, 5, 6, color);
    p.rect(x + 6, y + 2, 4, 6, color);
    p.rect(x + 6, y + 2, 1, 6, shade);
    p.rect(x + 10, y + 2, 2, 2, color);
    p.rect(x + 10, y + 6, 2, 2, color);
}

function drawWindow(p, x, y) {
    p.rect(x - 1, y - 1, 5, 8, '#383250');
    p.rect(x, y, 3, 6, '#ffc24d');
    p.rect(x, y + 3, 3, 3, '#f08c3a');
    p.set(x, y, '#383250');
    p.set(x + 2, y, '#383250');
    p.rect(x + 1, y, 1, 6, '#fff0a8');
    p.rect(x - 1, y + 7, 5, 1, '#8d84a3');
}

// A round tower of the given width. Returns nothing; its foot is at bottom
function drawTower(p, cx, top, bottom, width, { roof = 0, flag, windows = [], stone = STONE } = {}) {
    const x = cx - Math.floor(width / 2);
    drawMasonry(p, x, top, width, bottom - top, stone);
    if (roof) {
        p.rect(x - 1, top, width + 2, 3, stone.dark);
        drawRoof(p, cx, top, Math.floor(width / 2) + 4, roof);
        if (flag) drawFlag(p, cx, top - roof - 12, ...flag);
    } else {
        drawBattlements(p, x, top, width, stone);
        if (flag) drawFlag(p, cx, top - 17, ...flag);
    }
    windows.forEach(([dx, dy]) => drawWindow(p, cx + dx - 1, top + dy));
}

function drawCastle(p, cx, ground) {
    const red = ['#e0524f', '#a83a4a'];
    const gold = ['#ffd23e', '#d9932f'];

    // Behind: the keep and its turrets
    drawTower(p, cx - 62, ground - 148, ground, 20, { roof: 30, windows: [[0, 14]], stone: FAR_STONE });
    drawTower(p, cx + 62, ground - 148, ground, 20, { roof: 30, windows: [[0, 14]], stone: FAR_STONE });
    drawMasonry(p, cx - 42, ground - 150, 84, 150, STONE);
    drawBattlements(p, cx - 42, ground - 150, 84, STONE);
    drawTower(p, cx - 40, ground - 168, ground - 40, 18, { roof: 28, windows: [[0, 12], [0, 40]] });
    drawTower(p, cx + 40, ground - 168, ground - 40, 18, { roof: 28, windows: [[0, 12], [0, 40]] });
    drawTower(p, cx, ground - 186, ground - 60, 30, { roof: 40, flag: gold, windows: [[-6, 14], [6, 14], [0, 34]] });
    [-20, 0, 20].forEach(dx => drawWindow(p, cx + dx - 1, ground - 98));

    // Outer walls with their towers
    [-1, 1].forEach(side => {
        const wall = side < 0 ? cx - 170 : cx + 40;
        drawMasonry(p, wall, ground - 62, 130, 62, STONE);
        drawBattlements(p, wall, ground - 62, 130, STONE);
        [18, 48, 78].forEach(dx => drawWindow(p, wall + 16 + dx, ground - 42));
        drawTower(p, cx + side * 112, ground - 96, ground, 26, { windows: [[0, 18], [0, 44]] });
        drawTower(p, cx + side * 178, ground - 138, ground + 6, 34, { roof: 40, flag: red, windows: [[-7, 16], [7, 16], [0, 46], [0, 80]] });
    });

    // Gatehouse
    drawMasonry(p, cx - 34, ground - 78, 68, 78, STONE);
    drawBattlements(p, cx - 34, ground - 78, 68, STONE);
    drawTower(p, cx - 36, ground - 90, ground + 3, 20, { windows: [[0, 20], [0, 48]] });
    drawTower(p, cx + 36, ground - 90, ground + 3, 20, { windows: [[0, 20], [0, 48]] });
    for (let j = 0; j < 44; j++) {
        const half = j < 14 ? Math.round(Math.sqrt(14 ** 2 - (14 - j) ** 2)) : 14;
        p.rect(cx - half - 2, ground - 46 + j, half * 2 + 5, 3, STONE.light);
    }
    for (let j = 0; j < 44; j++) {
        const half = j < 14 ? Math.round(Math.sqrt(14 ** 2 - (14 - j) ** 2)) : 14;
        for (let i = -half; i <= half; i++) {
            p.set(cx + i, ground - 44 + j, (i + 14) % 5 === 0 || j % 7 === 0 ? '#3a2c3d' : j > 24 ? '#d9772f' : '#8a3f35');
        }
    }
}

function drawPine(p, x, bottom, height, color, rim) {
    for (let j = 0; j < height; j++) {
        const half = Math.round((j / height) * height * 0.22 + (j % 5) * 0.6);
        p.rect(x - half, bottom - height + j, half * 2 + 1, 1, color);
        if (j % 5 > 2) p.set(x - half, bottom - height + j, rim);
    }
    p.rect(x - 1, bottom, 2, 4, color);
}

// Sized for a window of 1920x1080 at 3 screen pixels per art pixel. Smaller windows
// show its bottom middle, so the castle stays within that part.
function drawLandingScene() {
    const p = new Picture(640, 360);
    const ground = 312;
    drawSky(p, 285);
    drawMoon(p, 545, 62, 19);
    [[60, 70, 90], [210, 42, 70], [400, 96, 110], [530, 130, 90], [20, 150, 120], [300, 120, 60]].forEach(([x, y, length]) => {
        const low = y > 90;
        drawCloud(p, x, y, length, low ? '#b0587a' : '#4f3a72', low ? '#7d426f' : '#3b2c5c');
    });
    drawMountains(p, 290, 92, '#5a3a69', '#79476f');
    drawRidge(p, 272, [[7, 43], [3, 13]], '#43305c', '#6d4470');
    for (let x = 0; x < p.width; x += randomInt(5, 10)) drawPine(p, x, 284, randomInt(12, 22), '#36284f', '#5a3a66');
    drawRidge(p, 292, [[3, 60], [1, 9]], '#2f2547', '#4c3a66');
    p.rect(120, ground - 8, 400, 20, '#2f2547');
    drawCastle(p, 320, ground);
    drawRidge(p, ground + 5, [[3, 70], [1, 11]], '#241c3a', '#4a3a62');
    for (let j = 0; j < 45; j++) { // the road to the gate
        const half = 13 + Math.round(j * 0.75);
        for (let i = -half; i <= half; i++) {
            p.set(320 + i + Math.round(Math.sin(j / 12) * 5), ground + j, (i * 3 + j * 5) % 11 === 0 ? '#5a4a66' : Math.abs(i) > half - 2 ? '#3c3052' : '#4a3c5c');
        }
    }
    for (let x = 2; x < p.width; x += randomInt(7, 15)) {
        if (Math.abs(x - 320) > 75) drawPine(p, x, randomInt(338, 356), randomInt(26, Math.abs(x - 320) > 205 ? 58 : 32), '#171229', '#33274d');
    }
    p.save('castle.png');
}

// ------------------------------------------------------------------- game page

// A wall that repeats in both directions
function drawWall() {
    const p = new Picture(128, 96);
    const [bw, bh] = [16, 8];
    p.rect(0, 0, p.width, p.height, '#1a1729');
    for (let row = 0; row < p.height / bh; row++) {
        for (let column = 0; column < p.width / bw; column++) {
            const x0 = column * bw + (row % 2 ? bw / 2 : 0);
            const y0 = row * bh;
            const [light, base, dark] = pick([
                ['#3f3a55', '#322e46', '#29253b'],
                ['#3f3a55', '#322e46', '#29253b'],
                ['#46405c', '#38334d', '#2c2840'],
                ['#39344d', '#2d293f', '#252135'],
            ]);
            const put = (i, j, color) => p.set((x0 + i) % p.width, y0 + j, color);
            for (let j = 0; j < bh - 1; j++) {
                for (let i = 0; i < bw - 1; i++) {
                    put(i, j, j === 0 || i === 0 ? light : j === bh - 2 || i === bw - 2 ? dark : base);
                }
            }
            for (let n = 0; n < 4; n++) put(randomInt(2, bw - 4), randomInt(2, bh - 4), random() < 0.5 ? dark : light);
            if (random() < 0.12) { // moss
                for (let i = randomInt(0, 4); i < randomInt(8, 14); i++) {
                    for (let j = 0; j <= randomInt(0, 2); j++) put(i, j, pick(['#3f5a45', '#35503f']));
                }
            }
        }
    }
    p.save('wall.png');
}

function drawBanner() {
    const p = new Picture(32, 72);
    p.rect(0, 2, 32, 2, '#8a5a33');
    p.rect(0, 2, 32, 1, '#b98045');
    [0, 30].forEach(x => p.rect(x, 1, 2, 4, '#ffd23e'));
    for (let x = 3; x < 29; x++) {
        const length = 64 - Math.round((13 - Math.abs(x - 15.5)) * 0.8);
        for (let y = 4; y < length; y++) {
            const edge = x < 5 || x > 26 || y > length - 3;
            const fold = x % 8 < 2;
            p.set(x, y, edge ? (fold ? '#c98a2f' : '#f0b83e') : fold ? '#7d2440' : y < 6 ? '#651d38' : '#a02f48');
        }
    }
    p.stamp(9, 18, [ // a tower
        '##..##..##..##',
        '##..##..##..##',
        '##############',
        '-#############',
        '.-----------#.',
        '..##########..',
        '..###....###..',
        '..##......##..',
        '..##......##..',
        '..##########..',
        '..##########..',
        '..####..####..',
        '..###....###..',
        '..###....###..',
        '..###....###..',
        '.############.',
        '##############',
        '--------------',
    ], { '#': '#ffd23e', '-': '#c98a2f' });
    p.save('banner.png');
}

function drawTorch() {
    const p = new Picture(32, 48);
    for (let y = 0; y < 34; y++) { // dithered glow
        for (let x = 0; x < 32; x++) {
            const glow = 1 - Math.hypot(x - 15.5, y - 16) / 16;
            if (glow > (BAYER[y % 4][x % 4] + 2) / 13) p.set(x, y, '#5f3b43');
        }
    }
    p.stamp(10, 6, [
        '.....r......',
        '.....rr.....',
        '....rrr..r..',
        '..r.roor.r..',
        '..rrroorrr..',
        '.rroooooorr.',
        '.rrooyyoorr.',
        '.roooyyyoor.',
        '.rooyywyyor.',
        '.rooywwyyor.',
        '..ooywwyoo..',
        '...oyyyyo...',
    ], { r: '#d9452f', o: '#f58a2c', y: '#ffd23e', w: '#fff6c8' });
    p.rect(11, 18, 10, 3, '#6f6a80');
    p.rect(11, 18, 10, 1, '#a39eb5');
    p.rect(13, 21, 6, 18, '#6e4527');
    p.rect(13, 21, 2, 18, '#96633a');
    p.rect(17, 21, 2, 18, '#4d2e1c');
    p.rect(11, 29, 10, 3, '#6f6a80');
    p.rect(11, 29, 10, 1, '#a39eb5');
    p.rect(14, 39, 4, 2, '#4d2e1c');
    p.save('torch.png');
}

// -------------------------------------------------------------------- controls

// Frames for CSS border-image: 16x16, of which the outer 5 pixels are the border
function drawFrame(name, { outline, light, base, dark, pressed = false }) {
    const p = new Picture(16, 16);
    p.rect(1, 0, 14, 16, outline);
    p.rect(0, 1, 16, 14, outline);
    p.rect(1, 1, 14, 14, base);
    const [top, bottom] = pressed ? [dark, light] : [light, dark];
    p.rect(1, 1, 14, 1, top);
    p.rect(1, 1, 1, 13, top);
    p.rect(1, pressed ? 14 : 13, 14, pressed ? 1 : 2, bottom);
    p.rect(14, 2, 1, 13, bottom);
    p.save(name);
}

// 24x24, of which the outer 8 pixels are the border: wood with iron corners around parchment
function drawPanel() {
    const p = new Picture(24, 24);
    p.rect(0, 0, 24, 24, '#2a1a1c');
    p.rect(1, 1, 22, 22, '#8a5a33');
    p.rect(1, 1, 22, 1, '#b98045');
    p.rect(1, 1, 1, 22, '#b98045');
    p.rect(2, 22, 21, 1, '#5f3a24');
    p.rect(22, 2, 1, 21, '#5f3a24');
    p.rect(4, 4, 16, 16, '#2a1a1c');
    p.rect(5, 5, 14, 14, '#ecd9ac');
    p.rect(5, 5, 14, 1, '#c9ae7c');
    p.rect(5, 5, 1, 14, '#c9ae7c');
    [0, 17].forEach(x => [0, 17].forEach(y => {
        p.rect(x, y, 7, 7, '#2a1a1c');
        p.rect(x + 1, y + 1, 5, 5, '#85809a');
        p.rect(x + 1, y + 1, 5, 1, '#b5b0c6');
        p.rect(x + 1, y + 5, 5, 1, '#5b566f');
        p.rect(x + 3, y + 3, 1, 1, '#2a1a1c');
    }));
    p.save('panel.png');
}

function drawFormMarks() {
    const tick = new Picture(9, 9);
    tick.stamp(0, 1, [
        '.......##',
        '......##.',
        '##...##..',
        '.##.##...',
        '..###....',
        '...#.....',
    ], { '#': '#8c2f45' });
    tick.save('tick.png');

    // Points right for a closed list of controls, down for a select
    const down = new Picture(7, 4);
    const right = new Picture(4, 7);
    for (let i = 0; i < 4; i++) {
        down.rect(i, i, 7 - 2 * i, 1, '#5f3a24');
        right.rect(i, i, 1, 7 - 2 * i, '#ffd23e');
    }
    down.save('arrow-down.png');
    right.save('arrow-right.png');
}

fs.mkdirSync(OUT_DIR, { recursive: true });
drawLandingScene();
drawWall();
drawBanner();
drawTorch();
drawPanel();
const GOLD = { outline: '#2a1a1c', light: '#ffe07a', base: '#e5a536', dark: '#a8641f' };
const GREY = { outline: '#17132a', light: '#b5b0c6', base: '#9a95b0', dark: '#5d5875' };
const RED = { outline: '#24101c', light: '#ee8071', base: '#b93a45', dark: '#701f38' };
Object.entries({ gold: GOLD, stone: GREY, red: RED }).forEach(([name, colors]) => {
    drawFrame(`button-${name}.png`, colors);
    drawFrame(`button-${name}-pressed.png`, { ...colors, pressed: true });
});
drawFrame('field.png', { outline: '#5f3a24', light: '#fffaf0', base: '#fbf1d3', dark: '#cdb88a', pressed: true });
drawFrame('plaque.png', { outline: '#120f20', light: '#5d5675', base: '#262138', dark: '#1b172b' });
drawFormMarks();

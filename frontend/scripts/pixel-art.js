// What the scripts that draw the game's pixel art share
const fs = require('fs');
const zlib = require('zlib');

// Random numbers that are the same on every run, so that the pictures are too
function createRandom(seed) {
    const random = () => {
        seed = (seed * 1103515245 + 12345) % 2147483648;
        return seed / 2147483648;
    };
    const randomInt = (min, max) => min + Math.floor(random() * (max - min + 1));
    const pick = (list) => list[randomInt(0, list.length - 1)];
    return { random, randomInt, pick };
}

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

    save(file) {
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
        fs.writeFileSync(file, Buffer.concat([
            Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
            chunk('IHDR', header),
            chunk('IDAT', zlib.deflateSync(Buffer.concat(rows), { level: 9 })),
            chunk('IEND', Buffer.alloc(0)),
        ]));
    }
}

const BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

module.exports = { BAYER, Picture, createRandom };

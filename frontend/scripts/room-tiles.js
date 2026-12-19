// The tiles of each room theme, drawn by generate-room-art.js. A tile is 10x10 art
// pixels: L, b and d are the light, base and dark colour of the block's material, and
// 1, 2 and 3 those of what lies on it. Other letters are a theme's own, dots are clear.
//
// What stands on blocks must not pass for something in play: no spikes, which look
// deadly, and nothing small and red, like an arrow's feathers.
//
// The jump pads and spikes of a map are in play. Their tiles, in PLAY_TILE_ART, look the
// same in every theme, so that a player knows them on any map.

const BRICK = [
    'LLLLLLLLLd',
    'Lbbbbbbbbd',
    'Lbbbbbbbbd',
    'bbbbbbbbbd',
    'dddddddddd',
    'LLLLdLLLLL',
    'bbbdLbbbbb',
    'bbbdLbbbbb',
    'bbbdbbbbbb',
    'dddddddddd',
];
const CRACKED_BRICK = [
    'LLLLdLLLLd',
    'LbbbdLbbbd',
    'Lbbdbbbbbd',
    'bbbbdbbbbd',
    'dddddddddd',
    'LLLLdLLLLL',
    'bbbdLbbdbb',
    'bbbdLbbbdb',
    'bbbdbbbdbb',
    'dddddddddd',
];
const MOSSY_BRICK = [
    'LLLLLLLLLd',
    'Lbbbbb22bd',
    'Lbbbb2232d',
    'bbbbbb33bd',
    'dddddddddd',
    'L22LdLLLLL',
    '2232Lbbbbb',
    '233dLbbbbb',
    'bbbdbbbbbb',
    'dddddddddd',
];
// One large block
const SLAB = [
    'LLLLLLLLLd',
    'Lbbbbbbbbd',
    'Lbbbbbbbbd',
    'Lbbbbbbbbd',
    'Lbbbbbbbbd',
    'Lbbbbbbbbd',
    'Lbbbbbbbbd',
    'Lbbbbbbbbd',
    'bbbbbbbbbd',
    'dddddddddd',
];
const EYE_SLAB = [
    'LLLLLLLLLd',
    'Lbbbbbbbbd',
    'Lbddddbbbd',
    'Ldbbbbdbbd',
    'Ldbddbdbbd',
    'LbddddLbbd',
    'LbbdbdbLbd',
    'LbdbbbdLbd',
    'bbbbbbbbbd',
    'dddddddddd',
];
// Clear ice that catches the light
const ICE_SLAB = [
    'LLLLLLLLLd',
    'LbbbbwLbbd',
    'LbbbwLbbbd',
    'LbbwLbbbwd',
    'LbwLbbbwLd',
    'LwLbbbwLbd',
    'LLbbbwLbbd',
    'LbbbwLbbbd',
    'bbbbLbbbbd',
    'dddddddddd',
];
const EARTH = [
    'bbbbbbbLbb',
    'bbLbbbbbbb',
    'bbbbbbbbbb',
    'bbbbbdbbbb',
    'bbbbbbbbLb',
    'bdbbbbbbbb',
    'bbbbLbbbbb',
    'bbbbbbbbdb',
    'Lbbbbbbbbb',
    'bbbdbbbbbb',
];
const STONY_EARTH = [
    'bbbbbbbLbb',
    'bLLLbbbbbb',
    'LLLLdbbbbb',
    'LLLLdbbLbb',
    'bdddbbbbbb',
    'bbbbbbLLLb',
    'bbbbbLLLLd',
    'bdbbbbdddb',
    'bbbbbbbbbb',
    'bbbdbbbbbb',
];
const GEM_EARTH = [
    'bbbbbbbLbb',
    'bbLbbbbbbb',
    'bbbbbdbbbb',
    'bbbbdpdbbb',
    'bbbdwpPdbb',
    'bbbdppPdbb',
    'bbbbdPdbbb',
    'bbbbbdbbdb',
    'Lbbbbbbbbb',
    'bbbdbbbbbb',
];
const ROCK = [
    'bbbLLbbbdb',
    'bbLbbbbdbb',
    'bLbbbbbdLb',
    'dbbbbbdbbL',
    'bddbbdbbbb',
    'bbLdddbbbb',
    'bLbbbddbbb',
    'Lbbbbbbddd',
    'bbbbbbbdLb',
    'dbbbbbdbbL',
];
const CRYSTAL_ROCK = [
    'bbbLLbbbdb',
    'bbLbbbbdbb',
    'bLbbcbbdLb',
    'dbbcwCdbbL',
    'bdbbCCdcbb',
    'bbLdddcwCb',
    'bLbbbddCCb',
    'Lbbbbbbddd',
    'bbbbbbbdLb',
    'dbbbbbdbbL',
];
const ORE_ROCK = [
    'bbbLLbbbdb',
    'bb11bbbdbb',
    'b122bbbdLb',
    'db23bbdbbL',
    'bddbbdb1bb',
    'bbLddd12bb',
    'bLbbbdd2bb',
    'L1bbbbbddd',
    '123bbbbdLb',
    'd3bbbbdbbL',
];

const GRASS = [
    ['1111111111', '2122122212', '2222222222', '3233223233', '.3..33.3..'],
    ['1111111111', '2212221221', '2222222222', '2332232332', '3..3.3..3.'],
];

// fills: inside a block. tops: what covers the top of the first fill on a block's top
// edge. plants: stands on a block, from the bottom of the cell above. hang: hangs from
// a block, from the top of the cell below. crumbles, if set: the cells of a crumbling
// platform, its left end, two middles and its right end, drawn on nothing; without it a
// crumbling platform looks like the top of a block, its two tops in turn.
const TILE_ART = {
    meadow: {
        colors: { L: '#bfc4d0', b: '#a9aebb', d: '#868c9c', 1: '#8fdc5a', 2: '#5fb53f', 3: '#3f8a35', p: '#f2789b', y: '#ffd84f', w: '#ffffff' },
        fills: [BRICK, CRACKED_BRICK, MOSSY_BRICK],
        tops: GRASS,
        plants: [
            ['..p.......', '.pyp...w..', '..p...wyw.', '..3....w..', '.232...3..', '..3...23..'],
            ['.....1....', '..1..2..1.', '..2.12.12.', '.12.2212..', '..222222..'],
        ],
        hang: ['2..3..2..3', '3..2..3..2', '...3.....3', '...2.....2', '...3......', '...2......'],
    },
    desert: {
        colors: { L: '#dba263', b: '#c38344', d: '#8a5429', 1: '#fadb91', 2: '#eabb63', 3: '#cf9244', g: '#6f9a4c', G: '#4f7838', p: '#ee7f93', w: '#f7efdc', s: '#cbbfa4' },
        fills: [SLAB, BRICK, EYE_SLAB],
        tops: [ // sand
            ['1111111111', '2111221122', '2222222222', '3222332223', '.333..33..'],
            ['1111111111', '1122111221', '2222222222', '2233222233', '33..3333..'],
        ],
        plants: [
            ['....p.....', '...gG.....', '...gG..gG.', '.gGgG..gG.', '.gGgGGGG..', '..GgG.....', '...gG.....', '...gG.....'],
            ['..wwww....', '.wwwwww...', '.wsswss...', '.wwwwww...', '..wsws....'],
        ],
        hang: ['3.33..333.', '..3....3..', '..3.......'],
    },
    castle: {
        colors: { L: '#938caf', b: '#766e95', d: '#4d4669', 1: '#e8c35a', 2: '#b83a4c', 3: '#842741', w: '#fff3cf', o: '#f2993a', i: '#57516e', m: '#8f88a8', h: '#a8754a', H: '#7c5236' },
        fills: [BRICK, CRACKED_BRICK, SLAB],
        tops: [ // a carpet with a gold hem
            ['2222222222', '2222222222', '3223223223', '1111111111', '3.3.3.3.3.'],
            ['2222222222', '2223222322', '3322332233', '1111111111', '3.3.3.3.3.'],
        ],
        plants: [ // candles, and a barrel
            ['...o......', '...w...o..', '...w...w..', '...w...w..', '..iii.iii.', '...i...i..', '..iii.iii.'],
            ['..hhhhh...', '.hhHhhHh..', '.mmmmmmm..', '.hhHhhHH..', '.hhHhhHH..', '.mmmmmmm..', '.hhHhhHH..', '..hhhHH...'],
        ],
        hang: ['...i......', '...m......', '...i......', '...m......', '..iii.....', '..iwi.....', '..iwi.....', '..iii.....'],
    },
    sky: {
        colors: { L: '#c9966f', b: '#ab7558', d: '#7d4f45', 1: '#8eeac0', 2: '#48c09b', 3: '#2c8d80', p: '#f58fb9', P: '#d8639a', y: '#ffe27a', w: '#ffffff' },
        fills: [EARTH, GEM_EARTH, STONY_EARTH],
        tops: GRASS,
        plants: [
            ['..pP......', '.pyPp..pP.', '..Pp..pyPp', '...3...Pp.', '...32..3..', '..23..23..'],
            ['......1...', '..1..12...', '..2..2..1.', '.12.12.12.', '..222222..'],
        ],
        hang: ['3.d.bd..3.', '2..dd...2.', '3...d...3.', '2.......p.', '3.........', 'p.........'],
    },
    cavern: {
        colors: { L: '#728b9b', b: '#536978', d: '#364854', 1: '#d0a8f5', 2: '#9b6cd4', 3: '#69449f', c: '#9fe9f5', C: '#55b7d6', w: '#f1fdff', p: '#8be0b4', P: '#46a88c', s: '#dfe9e2' },
        fills: [ROCK, CRYSTAL_ROCK, ORE_ROCK],
        tops: [ // glowing moss
            ['1111111111', '1221122112', '2222222222', '3223322332', '.3..3..33.'],
            ['1111111111', '2112211221', '2222222222', '2233223322', '33..3..3..'],
        ],
        plants: [ // crystals, and mushrooms
            ['.....c....', '....cwC...', '..c.cwC...', '.cwCcwC.c.', '.cwCcCCcwC', '.cCCcCCcCC'],
            ['.ppp......', 'pwpPP.....', 'pppwP.pp..', '..s..pwPP.', '..s...s...', '..s...s...'],
        ],
        hang: ['dbLbbd.dbd', '.dLbd...d.', '.dLbd...d.', '..bb......', '..db......', '...d......', '...d......'],
    },
    frost: {
        colors: { L: '#b3dbf6', b: '#7cafdf', d: '#4a79b3', 1: '#ffffff', 2: '#e6f1fd', 3: '#b7d0ec', w: '#ffffff', g: '#3f7d74', G: '#2c5c60', r: '#3fa08c', o: '#f08d3c', k: '#34405c' },
        fills: [BRICK, ICE_SLAB, CRACKED_BRICK],
        tops: [ // snow
            ['1111111111', '1111111111', '2211122211', '3222233223', '.33.3..33.'],
            ['1111111111', '1111111111', '1222112221', '2233222332', '33..333..3'],
        ],
        plants: [ // a pine, and a snowman
            ['....w.....', '...wgG....', '...gGG....', '..wwgGG...', '..ggGGG...', '.wwwgGGG..', '.gggGGGG..', '....k.....'],
            ['...www....', '...kwk....', '...woo....', '..rrrrr...', '..wwwww...', '.wwwkwww..', '.wwwwwww..', '..wwwww...'],
        ],
        hang: ['LLLLLLLLLL', 'wL.wLL.LwL', 'wL..wL..L.', '.L..wL..L.', '.L...L....', '.....L....', '.....L....'],
    },
    cloud: {
        colors: {
            L: '#fbfaff', b: '#e2def0', d: '#a69fc4', 1: '#ffe680', 2: '#efbd45', 3: '#b9852b',
            f: '#5f8fd6', F: '#3f68b0', k: '#8c86a8',
            // The clouds of the crumbling platforms: an outline, white, and their shade below
            o: '#6f93c9', c: '#ffffff', s: '#e1ecfa', S: '#bcd3f0',
        },
        fills: [BRICK, SLAB, CRACKED_BRICK], // white marble
        tops: [ // a gold cornice
            ['1111111111', '2122212221', '3333333333', '.3...3...3'],
            ['1111111111', '2212221222', '3333333333', '...3...3..'],
        ],
        plants: [ // a pennant, and a golden urn
            ['..fff.....', '..fFFf....', '..fF......', '..k.......', '..k.......', '..k.......', '.kkk......'],
            ['..1111....', '...22.....', '..1222....', '.122223...', '.122223...', '..2233....', '...23.....', '..1223....'],
        ],
        hang: ['ffffffff..', 'fFFFFFFf..', 'fFF1FFFf..', 'fFFFFFFf..', 'fFFFFFFf..', '.fFFFFf...', '..fFFf....', '...ff.....'],
        // Puffs on top, rounded ends, and a flat shaded base. Each meets the next at the
        // same height, so the middles go together in any order
        crumbles: {
            left: [
                '..........',
                '...ooo....',
                '..occcoooo',
                '.occcccccc',
                'occccccccc',
                'occccccccc',
                'occccccccc',
                'osssscssss',
                '.oSSssssSS',
                '..oooooooo',
            ],
            middles: [
                [
                    '...oooo...',
                    '..occcco..',
                    'ooccccccoo',
                    'cccccccccc',
                    'cccccccccc',
                    'cccccccccc',
                    'cccccccccc',
                    'sssscsssss',
                    'SSssssSSSS',
                    'oooooooooo',
                ],
                [
                    '......oo..',
                    '.ooo.occo.',
                    'occcocccco',
                    'cccccccccc',
                    'cccccccccc',
                    'cccccccccc',
                    'cccccccccc',
                    'ssssssscss',
                    'SSSssssSSS',
                    'oooooooooo',
                ],
            ],
            right: [
                '..........',
                '....ooo...',
                'ooooccco..',
                'cccccccco.',
                'ccccccccco',
                'ccccccccco',
                'ccccccccco',
                'ssssscssso',
                'SSssssSSo.',
                'oooooooo..',
            ],
        },
    },
};

// A jump pad at rest and thrown open: an orange plate on a spring, on a metal foot
const JUMP_PAD = [
    '..........',
    '..........',
    '..........',
    '.oooooooo.',
    '.OOOOOOOO.',
    '...s..s...',
    '....ss....',
    '...s..s...',
    '.kkkkkkkk.',
    'kkkkkkkkkk',
];
const JUMP_PAD_UP = [
    '.oooooooo.',
    '.OOOOOOOO.',
    '...s..s...',
    '....ss....',
    '...s..s...',
    '....ss....',
    '...s..s...',
    '....ss....',
    '.kkkkkkkk.',
    'kkkkkkkkkk',
];
// Three steel spikes, lit from the left, on a plate
const SPIKES = [
    '..........',
    '.w...w...w',
    '.w..wS..wS',
    'wS..wS..wS',
    'wS.wwSS.wS',
    'wSSwwSSwwS',
    'wwSwwSSwwS',
    'wwSSwwSSwS',
    'wwSSwwSSSS',
    'kkkkkkkkkk',
];

// The tiles of the cells in play, in the order of their columns after a theme's own
const PLAY_TILE_ART = {
    colors: { o: '#f6a13a', O: '#c4622b', s: '#a7afb9', k: '#4c525c', w: '#eef2f6', S: '#8e99a6' },
    tiles: [JUMP_PAD, JUMP_PAD_UP, SPIKES],
};

module.exports = { PLAY_TILE_ART, TILE_ART };

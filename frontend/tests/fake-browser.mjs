// Stand-ins for the parts of the browser the game client uses, shared by tests
// that draw whole frames or run the Game itself.

// A 2D context that records what is drawn, each entry as {name, args, x, y}:
// the method, its arguments, and where its first point is on the canvas once
// the context's transform is applied.
export class FakeContext {
    constructor(canvas) {
        this.canvas = canvas;
        this.drawn = [];
        this.matrix = [1, 0, 0, 1, 0, 0];
        this.stack = [];
    }

    save() { this.stack.push(this.matrix); }
    restore() { this.matrix = this.stack.pop() ?? this.matrix; }
    getTransform() { return this.matrix; }
    setTransform(...args) { this.matrix = Array.isArray(args[0]) ? args[0] : args; }

    multiply([a, b, c, d, e, f]) {
        const [A, B, C, D, E, F] = this.matrix;
        this.matrix = [A * a + C * b, B * a + D * b, A * c + C * d, B * c + D * d, A * e + C * f + E, B * e + D * f + F];
    }

    translate(x, y) { this.multiply([1, 0, 0, 1, x, y]); }
    scale(x, y) { this.multiply([x, 0, 0, y, 0, 0]); }
    rotate(angle) {
        const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
        this.multiply([cos, sin, -sin, cos, 0, 0]);
    }

    record(name, args, x, y) {
        const [a, b, c, d, e, f] = this.matrix;
        this.drawn.push({ name, args, x: a * x + c * y + e, y: b * x + d * y + f, fillStyle: this.fillStyle });
    }

    fillRect(...args) { this.record('fillRect', args, args[0], args[1]); }
    strokeRect(...args) { this.record('strokeRect', args, args[0], args[1]); }
    arc(...args) { this.record('arc', args, args[0], args[1]); }
    ellipse(...args) { this.record('ellipse', args, args[0], args[1]); }
    fillText(...args) { this.record('fillText', args, args[1], args[2]); }
    drawImage(...args) {
        // As in a browser, for a canvas without a size
        if (args[0].width === 0 || args[0].height === 0) throw new Error('InvalidStateError');
        const [x, y] = args.length > 5 ? args.slice(5) : args.slice(1);
        this.record('drawImage', args, x, y);
    }

    measureText(text) { return { width: text.length * 8 }; }
    beginPath() {}
    closePath() {}
    moveTo() {}
    lineTo() {}
    stroke() {}
    strokeText() {}
    fill() {}
}

export class FakeCanvas {
    constructor(width = 800, height = 800) {
        Object.assign(this, { width, height, clientWidth: width, clientHeight: height, clientLeft: 0, clientTop: 0 });
        this.style = {};
        this.isConnected = true;
        this.ctx = new FakeContext(this);
    }

    getContext() { return this.ctx; }
    getBoundingClientRect() { return { left: 0, top: 0 }; }
    addEventListener() {}
}

// Installs the browser globals GameModule.js needs, and returns what the tests
// control: the messages the client sent and the listeners it added
export function installFakeBrowser() {
    const listeners = {};
    const addEventListener = (type, listener) => { (listeners[type] ??= new Set()).add(listener); };
    const removeEventListener = (type, listener) => { listeners[type]?.delete(listener); };
    const sent = [];

    globalThis.WebSocket = class {
        static OPEN = 1;
        readyState = 1;
        send(message) { sent.push(JSON.parse(message)); }
        close() {}
    };
    globalThis.Image = class {};
    globalThis.requestAnimationFrame = () => 1;
    globalThis.cancelAnimationFrame = () => {};
    globalThis.document = { createElement: () => new FakeCanvas(), addEventListener, removeEventListener, hasFocus: () => true };
    globalThis.window = { addEventListener, removeEventListener };

    return {
        sent,
        dispatch: (type, event) => listeners[type]?.forEach(listener => listener(event)),
    };
}

// A controller as a browser reports it. Set axes and buttons to what is held, as in
// fakePad({ axes: { 0: 1 }, buttons: { 7: 0.5 } }) for the left stick and half a right trigger.
export const fakePad = ({ axes = {}, buttons = {}, ...state } = {}) => ({
    index: 0, connected: true, mapping: 'standard',
    axes: Array.from({ length: 4 }, (_, i) => axes[i] ?? 0),
    buttons: Array.from({ length: 17 }, (_, i) => ({ value: buttons[i] ?? 0, pressed: (buttons[i] ?? 0) > 0 })),
    ...state,
});

// A Web Audio API that starts suspended, as before the first click or key, and
// lists every oscillator and noise source it started, with the peak of its gain
// and the times it starts and stops at
export class FakeAudioContext {
    static created = [];

    constructor() {
        this.state = 'suspended';
        this.currentTime = 5; // the page has been open for a while
        this.sampleRate = 8000;
        this.destination = {};
        this.started = [];
        FakeAudioContext.created.push(this);
    }

    resume() {
        this.state = 'running';
        return Promise.resolve();
    }

    param() {
        const param = {
            peak: 0,
            setValueAtTime: (value) => { param.peak = Math.max(param.peak, value); },
            exponentialRampToValueAtTime: (value) => {
                if (!(value > 0)) throw new RangeError('an exponential ramp needs a value above 0');
            },
        };
        return param;
    }

    node(extra) {
        const node = { outputs: [], connect: (other) => { node.outputs.push(other); }, ...extra };
        return node;
    }

    source(extra) {
        const node = this.node({
            start: (at) => {
                let next = node;
                while (next && !next.gain) [next] = next.outputs;
                node.entry = { wave: node.type ?? 'noise', peak: next.gain.peak, start: at };
                this.started.push(node.entry);
            },
            stop: (at) => { node.entry.stop = at; },
            ...extra,
        });
        return node;
    }

    createGain() { return this.node({ gain: this.param() }); }
    createBiquadFilter() { return this.node({ frequency: this.param() }); }
    createOscillator() { return this.source({ frequency: this.param() }); }
    createBufferSource() { return this.source({}); }
    createBuffer(channels, length) { return { getChannelData: () => new Float32Array(length) }; }
}

// Replaces performance.now() for the rest of a test. Set clock.now to move it.
export function fakeClock(t, now = 10_000) {
    const clock = { now };
    t.mock.method(performance, 'now', () => clock.now);
    return clock;
}

export const playerState = (id, state) => ({
    id, objectType: 'player', name: id, x: 100, y: 100, dx: 0, dy: 0, dead: false, dir: 0,
    sht: false, shcd: 5000, ac: 4, ...state,
});
export const arrowState = (id, state) => ({
    id, objectType: 'arrow', x: 50, y: 50, dx: 10, dy: 0, dir: 0, ag: false, ...state,
});
// A 100 px square block with its top left corner at (x, y)
export const blockState = (id, x, y) => ({
    id, objectType: 'block', pts: [[0, 0], [100, 0], [100, 100], [0, 100]].map(([dx, dy]) => ({ X: x + dx, Y: y + dy })),
});

export const statesById = (...states) => Object.fromEntries(states.map(state => [state.id, state]));
export const playerDied = (objectID, killerID, position = { x: 100, y: 100 }) => ({
    type: 'player_died', data: { objectID, killerID, ...position },
});

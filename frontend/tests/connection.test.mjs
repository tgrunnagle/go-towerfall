import assert from 'node:assert/strict';
import { test } from 'node:test';

import { PLAYER_ID, keyMessage, loadGameWithInput, playerUpdate } from './fake-game.mjs';

// A connection whose events the test decides. A connection of the browser does not
// deliver its close event before close() returns, and neither does this one.
class FakeSocket {
    static OPEN = 1;
    static opened = [];
    readyState = 0;
    sent = [];
    closeCode = null;

    constructor(url) {
        this.url = url;
        FakeSocket.opened.push(this);
    }

    send(message) { this.sent.push(JSON.parse(message)); }
    close(code) {
        this.closeCode = code;
        this.readyState = 2;
    }

    open() {
        this.readyState = 1;
        this.onopen({});
    }
    receive(type, payload) { this.onmessage({ data: JSON.stringify({ type, payload }) }); }
    end(code) {
        this.readyState = 3;
        this.onclose({ code, reason: '' });
    }
}

const ROOM_ID = 'room&1';
const rejoinMessage = (roomId, playerId = PLAYER_ID) => ({ type: 'RejoinGame', payload: { roomId, playerId, playerToken: 'token' } });
const rejoined = { success: true, playerId: PLAYER_ID, roomName: 'Room' };

// The game in a room, with the connections it opens and what it reports to the page
const loadGameInRoom = async (t) => {
    const { game, canvas, press, release } = await loadGameWithInput(t);
    game.cleanupGame();
    t.mock.method(console, 'error', () => {});
    globalThis.WebSocket = FakeSocket;
    FakeSocket.opened = [];

    const shown = { connected: null, error: null, roomName: null };
    const errors = [];
    const enter = (roomId, playerId = PLAYER_ID) => game.initGame(canvas, roomId, playerId, 'token', 800, 600, {
        onConnectionChange: (isConnected) => { shown.connected = isConnected; },
        onGameInfoChange: ({ roomName }) => { shown.roomName = roomName; },
        onError: (message) => {
            shown.error = message;
            errors.push(message);
        },
    });
    enter(ROOM_ID);
    return { game, enter, press, release, shown, errors, sockets: FakeSocket.opened };
};

test('a game opens one connection, which names its room, also when it is initialized twice', async (t) => {
    const { enter, shown, sockets } = await loadGameInRoom(t);
    enter(ROOM_ID);
    assert.equal(sockets.length, 1);
    assert.equal(new URL(sockets[0].url).search, '?roomId=room%261');
    assert.equal(shown.connected, false);

    sockets[0].open();
    assert.equal(shown.connected, true);
    shown.connected = null;
    enter(ROOM_ID);
    assert.equal(shown.connected, true, 'a page that comes back learns that the game is connected');
    assert.equal(sockets.length, 1);
    assert.deepEqual(sockets[0].sent, [rejoinMessage(ROOM_ID)]);
});

test('exiting a game says so and closes its connection normally', async (t) => {
    const { game, sockets: [socket] } = await loadGameInRoom(t);
    socket.open();
    game.exitGame();
    assert.deepEqual(socket.sent.at(-1), { type: 'ExitGame', payload: {} });
    assert.equal(socket.closeCode, 1000);
});

test('a game in another room exits the open one, whose late events change nothing', async (t) => {
    const cancelled = [];
    const { game, enter, shown, sockets } = await loadGameInRoom(t);
    globalThis.cancelAnimationFrame = (id) => cancelled.push(id);
    game.animationFrame = 7;
    const [first] = sockets;
    first.open();
    first.receive('RejoinGameResponse', rejoined);

    enter('room-2');
    assert.deepEqual(cancelled, [7], 'one render loop is left');
    assert.deepEqual(first.sent.at(-1), { type: 'ExitGame', payload: {} });
    assert.equal(first.closeCode, 1000);
    const [, second] = sockets;
    second.open();
    assert.deepEqual(second.sent, [rejoinMessage('room-2')]);

    Object.assign(shown, { connected: true, error: null, roomName: null });
    first.receive('RejoinGameResponse', rejoined);
    first.receive('GameState', playerUpdate());
    first.receive('ErrorMessage', { message: 'late' });
    first.onerror({});
    first.end(1006);
    assert.deepEqual(shown, { connected: true, error: null, roomName: null });
    assert.deepEqual(game.gameStateManager.gameObjects, {});
    assert.equal(game.socket, second);
    assert.equal(game.reconnectTimeout, null);
});

test('a server error message is shown on the page', async (t) => {
    const { errors, sockets: [socket] } = await loadGameInRoom(t);
    socket.open();
    socket.receive('RejoinGameResponse', rejoined);
    errors.length = 0;

    socket.receive('ErrorMessage', { message: 'Room not found' });
    assert.deepEqual(errors, ['Room not found']);
});

test('repeated server errors show one error', async (t) => {
    const { errors, shown, sockets: [socket] } = await loadGameInRoom(t);
    socket.open();
    socket.receive('RejoinGameResponse', rejoined);
    errors.length = 0;

    for (let i = 0; i < 3; i++) {
        socket.receive('ErrorMessage', { message: 'Room not found' });
        assert.equal(shown.error, 'Room not found');
    }
    assert.deepEqual(errors, Array(3).fill('Room not found'), 'the same text each time');
});

test('a game as another player in the same room exits the open one', async (t) => {
    const { enter, sockets } = await loadGameInRoom(t);
    const [first] = sockets;
    first.open();

    enter(ROOM_ID, 'player-2');
    assert.deepEqual(first.sent.at(-1), { type: 'ExitGame', payload: {} });
    assert.equal(first.closeCode, 1000);
    assert.equal(sockets.length, 2);
    sockets[1].open();
    assert.deepEqual(sockets[1].sent, [rejoinMessage(ROOM_ID, 'player-2')]);
});

test('a dropped connection is tried again every 2 s, one attempt at a time, until the player exits', async (t) => {
    const { game, shown, sockets } = await loadGameInRoom(t);
    t.mock.timers.enable({ apis: ['setTimeout'] });
    sockets[0].open();
    const dropNewest = () => {
        sockets.at(-1).onerror({});
        sockets.at(-1).end(1006);
    };
    dropNewest();
    assert.deepEqual([shown.connected, shown.error], [false, 'Connection error']);

    for (const attempts of [1, 2, 3]) {
        t.mock.timers.tick(1999);
        assert.equal(sockets.length, attempts);
        t.mock.timers.tick(1);
        assert.equal(sockets.length, attempts + 1);
        t.mock.timers.tick(10_000);
        assert.equal(sockets.length, attempts + 1, 'none while one is under way');
        assert.equal(sockets.at(-1).url, sockets[0].url);
        dropNewest();
    }

    game.exitGame();
    t.mock.timers.tick(10_000);
    assert.equal(sockets.length, 4);
});

for (const code of [1000, 1001]) {
    test(`a close with code ${code} is not tried again`, async (t) => {
        const { shown, sockets } = await loadGameInRoom(t);
        t.mock.timers.enable({ apis: ['setTimeout'] });
        sockets[0].open();
        sockets[0].end(code);
        t.mock.timers.tick(10_000);
        assert.equal(shown.connected, false);
        assert.equal(sockets.length, 1);
    });
}

test('after a drop the client rejoins, clears the error and walks on with the held keys', async (t) => {
    const { press, release, shown, sockets } = await loadGameInRoom(t);
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const [first] = sockets;
    first.open();
    first.receive('RejoinGameResponse', rejoined);
    assert.equal(shown.error, null);
    ['d', 'w', 'a'].forEach(key => press(key));

    first.onerror({});
    first.end(1006);
    release('a');
    t.mock.timers.tick(2000);
    const [, second] = sockets;
    second.open();
    assert.equal(shown.connected, true);
    assert.deepEqual(second.sent, [rejoinMessage(ROOM_ID)], 'keys wait for the rejoin');

    second.receive('RejoinGameResponse', rejoined);
    assert.equal(shown.error, null);
    assert.deepEqual(second.sent.slice(1), [keyMessage('D', true)], 'not W, which would jump, nor A, let go since');
});

test('a refused rejoin shows its error and is not tried again', async (t) => {
    const { enter, shown, sockets } = await loadGameInRoom(t);
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const [first] = sockets;
    first.open();
    first.end(1006);
    t.mock.timers.tick(2000);
    const [, second] = sockets;
    second.open();
    second.receive('RejoinGameResponse', { success: false, error: 'Room not found' });
    assert.equal(second.closeCode, 1000);
    second.end(1006);
    t.mock.timers.tick(10_000);
    assert.equal(sockets.length, 2);
    // Still connected for the page, which would otherwise say that it is connecting
    assert.deepEqual([shown.connected, shown.error], [true, 'Room not found']);

    enter(ROOM_ID);
    assert.equal(sockets.length, 3, 'coming back to the page tries once more');
});

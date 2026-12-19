import { expect, heldPlayers, startTwoPlayerGame, test } from './game.js';

// The Foundry: its floor is at y=500, so a player that stands on it has its centre at FLOOR_Y
const MAP_TYPE = 'foundry';
const FLOOR_Y = 480;
// How far a jump lifts a player, and a throw of a jump pad: about 257 px
const JUMP_RISE_PX = 200;
// How close to the centre of a cell a player lets go of its key to fall onto it
const OVER_CELL_PX = 6;
// The middle of the map, which is 800 px wide
const MIDDLE_X = 400;

// The x of the centre of a cell, which is 20 px wide
const centreOf = (cell) => cell.x + 10;

// The tiles the game client in this page holds, as {objectType, x, y}
const heldTiles = (page) => page.evaluate(() =>
  Object.values(window.gameInstance.gameStateManager.gameObjects)
    .map(object => object.serverState)
    .filter(({ objectType }) => objectType === 'jump_pad' || objectType === 'spikes')
    .map(({ objectType, x, y }) => ({ objectType, x, y })));

// Watches, in the page, how high a player rises in each flight that starts on the floor, as
// window.highestRise, and whether it has died, as window.died. Read on every update, as a page
// that is not in front draws no frames
const watchFlights = (page, name, floorY) => page.evaluate(([name, floorY]) => {
  window.highestRise = 0;
  window.died = false;
  let topY = null;
  const manager = window.gameInstance.gameStateManager;
  const handle = manager.handleGameStateUpdate;
  manager.handleGameStateUpdate = (payload) => {
    handle(payload);
    const player = Object.values(manager.gameObjects)
      .find(object => object.serverState.objectType === 'player' && object.serverState.name === name);
    if (!player) return;
    const { y, dead } = player.serverState;
    if (dead) {
      window.died = true;
      topY = null;
    } else if (Math.abs(y - floorY) < 2) {
      topY = floorY;
    } else if (topY !== null) {
      topY = Math.min(topY, y);
      window.highestRise = Math.max(window.highestRise, floorY - topY);
    }
  };
}, [name, floorY]);

// The player's own state, as its page holds it
const ownState = (page, name) => page.evaluate((name) => {
  const player = Object.values(window.gameInstance.gameStateManager.gameObjects)
    .find(object => object.serverState.objectType === 'player' && object.serverState.name === name);
  return player && { x: player.serverState.x, y: player.serverState.y, dead: player.serverState.dead };
}, name);

// Holds a key, 'a', 'd' or null for none, and releases the one held before
async function steer(page, held, key) {
  if (held.key === key) return;
  if (held.key) await page.keyboard.up(held.key);
  if (key) await page.keyboard.down(key);
  held.key = key;
}

// Steers the player until done() is true: once it has stood on the floor in this life, towards
// the centre of the nearest of cells. Over the cell it lets go, and falls onto it. Before that it
// walks off its platform towards the middle of the map, and lets go while it falls, so that it
// drops onto the floor between the spikes at the edges: one that holds its key flies off the side,
// comes back on the other one, and lands in spikes. A player that dies respawns on any spawn
// point, a platform too, and starts again: a body on the floor has not reached it. A wall stops a
// player until its key is pressed again, as a person would
async function steerTo(page, name, cells, done, timeout) {
  const held = { key: null };
  const deadline = Date.now() + timeout;
  let reachedFloor = false;
  // The key that takes the player off its platform in this life
  let downKey = null;
  let still = 0;
  let lastX = null;
  let lastY = null;
  while (!await done() && Date.now() < deadline) {
    const { x, y, dead } = await ownState(page, name);
    const falling = lastY !== null && y > lastY;
    lastY = dead ? null : y;
    let key = null;
    if (dead) {
      reachedFloor = false;
      downKey = null;
    } else {
      reachedFloor ||= Math.abs(y - FLOOR_Y) < 2;
      downKey ??= x < MIDDLE_X ? 'd' : 'a';
      if (!falling) key = downKey;
    }
    if (reachedFloor) {
      const nearest = cells.reduce((best, cell) => Math.abs(centreOf(cell) - x) < Math.abs(centreOf(best) - x) ? cell : best);
      const gap = centreOf(nearest) - x;
      if (Math.abs(gap) < OVER_CELL_PX) key = null;
      else if (gap > 0) key = 'd';
      else key = 'a';
    }
    still = held.key && x === lastX ? still + 1 : 0;
    lastX = x;
    if (still >= 10) {
      await steer(page, held, null);
      still = 0;
    }
    await steer(page, held, key);
    await page.waitForTimeout(30);
  }
  await steer(page, held, null);
}

test('on the Foundry a player rises on a jump pad higher than a jump and dies in spikes, and the other browser sees both', async ({ newPlayerPage }) => {
  test.setTimeout(90_000);
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: MAP_TYPE });
  await expect.poll(async () => (await heldTiles(bob)).length).toBeGreaterThanOrEqual(4);
  const tiles = await heldTiles(alice);
  const ofType = (type) => tiles.filter(({ objectType }) => objectType === type);
  await watchFlights(bob, 'Alice', FLOOR_Y);
  // The keys go to the page in front
  await alice.bringToFront();

  // Bob sees Alice rise from the floor higher than a jump lifts her
  const risen = () => bob.evaluate(() => window.highestRise);
  await steerTo(alice, 'Alice', ofType('jump_pad'), async () => await risen() > JUMP_RISE_PX + 20, 30_000);
  expect(await risen()).toBeGreaterThan(JUMP_RISE_PX + 20);

  // And spikes kill her, which may have happened on the way already
  await bob.evaluate(() => { window.died = false; });
  await steerTo(alice, 'Alice', ofType('spikes'), () => bob.evaluate(() => window.died), 20_000);
  expect(await bob.evaluate(() => window.died)).toBe(true);
  for (const page of [alice, bob]) {
    await expect.poll(() => page.evaluate(() => window.gameInstance.gameStateManager.killFeed.lines
      .map(({ parts }) => parts.map(({ name }) => name).join('')))).toContain('Spikes \u2192 Alice');
  }
});

test('on the Foundry with spikes off a player walks across the spikes and lives, and the other browser sees it', async ({ newPlayerPage }) => {
  test.setTimeout(90_000);
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: MAP_TYPE, featuresOff: ['Spikes'] });
  for (const page of [alice, bob]) {
    await expect.poll(() => page.evaluate(() => window.gameInstance.gameStateManager.settings?.disabledFeatures)).toEqual(['spikes']);
  }
  await expect.poll(async () => (await heldTiles(bob)).length).toBeGreaterThanOrEqual(4);
  const spikes = (await heldTiles(alice)).filter(({ objectType }) => objectType === 'spikes');
  expect(spikes.length).toBeGreaterThan(0);
  await watchFlights(bob, 'Alice', FLOOR_Y);
  await alice.bringToFront();

  // Bob's page notes, on every update, whether Alice has stood on the floor so close to the centre
  // of a cell of spikes that they would kill her: closer than 20 px, against about 25 px that kill
  await bob.evaluate(([cells, floorY]) => {
    window.inSpikes = false;
    const manager = window.gameInstance.gameStateManager;
    const handle = manager.handleGameStateUpdate;
    manager.handleGameStateUpdate = (payload) => {
      handle(payload);
      const alice = Object.values(manager.gameObjects)
        .find(object => object.serverState.objectType === 'player' && object.serverState.name === 'Alice');
      const { x, y, dead } = alice?.serverState ?? {};
      if (alice && !dead && Math.abs(y - floorY) < 2 && cells.some(cell => Math.abs(cell.x + 10 - x) < 20)) window.inSpikes = true;
    };
  }, [spikes, FLOOR_Y]);
  const inSpikes = () => bob.evaluate(() => window.inSpikes);

  // Alice comes down to the floor and walks into the spikes
  await steerTo(alice, 'Alice', spikes, inSpikes, 30_000);
  expect(await inSpikes()).toBe(true);

  // And walks on across them, and never dies
  await alice.waitForTimeout(500);
  const { x } = await ownState(alice, 'Alice');
  const [key, direction] = x < MIDDLE_X ? ['d', 1] : ['a', -1];
  await alice.keyboard.down(key);
  await expect.poll(async () => ((await ownState(alice, 'Alice')).x - x) * direction).toBeGreaterThan(30);
  await alice.keyboard.up(key);
  expect(await bob.evaluate(() => window.died)).toBe(false);
  for (const page of [alice, bob]) {
    expect((await heldPlayers(page)).find(({ name }) => name === 'Alice').dead).toBe(false);
    expect(await page.evaluate(() => window.gameInstance.gameStateManager.killFeed.lines.length)).toBe(0);
  }
});

// The crumbling platforms the game client in this page holds, as {left, right, gone}
const heldCrumbles = (page) => page.evaluate(() =>
  Object.values(window.gameInstance.gameStateManager.gameObjects)
    .map(object => object.serverState)
    .filter(({ objectType }) => objectType === 'crumble')
    .map(({ pts, gone }) => ({ left: Math.min(...pts.map(p => p.X)), right: Math.max(...pts.map(p => p.X)), gone })));

// Watches, in the page, the first crumbling platform it holds: window.crumbleGone lists each
// value its gone took, in turn, and window.fellThrough says whether the player named fell below
// the floor while it was gone. Read on every update, as a page that is not in front draws no frames.
// For each value in crumbleGone, window.crumbleRecords keeps one record of where it came from: the
// update that carried it (its seq, fullUpdate and simTimeMs), the platform's goesMs, whether the
// player named is dead, and the round and phase of the match as the page holds them, or null in
// free play. A failed check of crumbleGone prints them
const watchCrumble = (page, name, floorY) => page.evaluate(([name, floorY]) => {
  window.crumbleGone = [];
  window.crumbleRecords = [];
  window.fellThrough = false;
  const manager = window.gameInstance.gameStateManager;
  const handle = manager.handleGameStateUpdate;
  manager.handleGameStateUpdate = (payload) => {
    handle(payload);
    const objects = Object.values(manager.gameObjects).map(object => object.serverState);
    const crumble = objects.find(({ objectType }) => objectType === 'crumble');
    if (!crumble) return;
    const player = objects.find(({ objectType, name: playerName }) => objectType === 'player' && playerName === name);
    if (window.crumbleGone.at(-1) !== crumble.gone) {
      window.crumbleGone.push(crumble.gone);
      window.crumbleRecords.push({
        gone: crumble.gone,
        seq: payload.seq ?? null,
        fullUpdate: payload.fullUpdate ?? null,
        simTimeMs: payload.simTimeMs ?? null,
        goesMs: crumble.goesMs ?? null,
        dead: player?.dead ?? null,
        round: manager.match?.round ?? null,
        phase: manager.match?.phase ?? null,
      });
    }
    if (crumble.gone && player && !player.dead && player.y > floorY + 30) window.fellThrough = true;
  };
}, [name, floorY]);

// Polls the page's window.crumbleGone until it equals expected. When it does not in time, the
// error says how each value came about, one record of window.crumbleRecords per line
async function expectCrumbleGone(page, expected, timeout) {
  try {
    await expect.poll(() => page.evaluate(() => window.crumbleGone), { timeout }).toEqual(expected);
  } catch (error) {
    const records = await page.evaluate(() => window.crumbleRecords).catch(() => null);
    const lines = records ? records.map(record => JSON.stringify(record)) : ['(the page could not be read)'];
    throw new Error(`${error.message}\n\nEach change of gone the page saw:\n${lines.join('\n')}`);
  }
}

test('on the Foundry a player that stands still on the crumbling platform falls through, and both browsers see it go and come back', async ({ newPlayerPage }) => {
  test.setTimeout(90_000);
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: MAP_TYPE });
  await expect.poll(async () => (await heldCrumbles(bob)).length).toBeGreaterThanOrEqual(1);
  const [crumble] = await heldCrumbles(alice);
  expect(crumble.gone).toBe(false);
  const middle = (crumble.left + crumble.right) / 2;
  for (const page of [alice, bob]) await watchCrumble(page, 'Alice', FLOOR_Y);
  await alice.bringToFront();

  // Alice comes down to the floor, walks to the middle of the platform and stands still there.
  // Above the floor she walks off what she stands on, the same way until she is down, and lets
  // go as she falls, so that she comes straight down
  const held = { key: null };
  const deadline = Date.now() + 30_000;
  let lastY = null;
  let off = null;
  while (!await bob.evaluate(() => window.crumbleGone.includes(true)) && Date.now() < deadline) {
    const { x, y, dead } = await ownState(alice, 'Alice');
    const standing = lastY !== null && Math.abs(y - lastY) < 0.5;
    lastY = y;
    let key = null;
    if (!dead && Math.abs(y - FLOOR_Y) >= 2) {
      off ??= x < middle ? 'd' : 'a';
      key = standing ? off : null;
    } else {
      off = null;
      if (!dead && Math.abs(middle - x) >= OVER_CELL_PX) key = x < middle ? 'd' : 'a';
    }
    await steer(alice, held, key);
    await alice.waitForTimeout(30);
  }
  await steer(alice, held, null);

  // Both see it go, and Alice fall through it, and 5 s later both see it back
  for (const page of [alice, bob]) {
    await expectCrumbleGone(page, [false, true], 5_000);
    await expect.poll(() => page.evaluate(() => window.fellThrough), { timeout: 5_000 }).toBe(true);
  }
  for (const page of [alice, bob]) {
    await expectCrumbleGone(page, [false, true, false], 15_000);
  }
});

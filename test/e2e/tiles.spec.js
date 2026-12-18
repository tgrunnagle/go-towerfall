import { expect, startTwoPlayerGame, test } from './game.js';

// The Foundry: its floor is at y=500, so a player that stands on it has its centre at FLOOR_Y
const MAP_TYPE = 'foundry';
const FLOOR_Y = 480;
// How far a jump lifts a player, and a throw of a jump pad: about 257 px
const JUMP_RISE_PX = 200;
// How close to the centre of a cell a player lets go of its key to fall onto it
const OVER_CELL_PX = 6;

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

// Steers the player until done() is true: once it has been on the floor, towards the centre of
// the nearest of cells, and before that to the right, which takes it down from the platforms.
// Over the cell it lets go, and falls onto it. A wall stops a player until its key is pressed
// again, as a person would
async function steerTo(page, name, cells, done, timeout) {
  const held = { key: null };
  const deadline = Date.now() + timeout;
  let reachedFloor = false;
  let still = 0;
  let lastX = null;
  while (!await done() && Date.now() < deadline) {
    const { x, y } = await ownState(page, name);
    reachedFloor ||= Math.abs(y - FLOOR_Y) < 2;
    let key = 'd';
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

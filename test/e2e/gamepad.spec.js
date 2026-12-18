import {
  aimAt, createGame, DRAW_MS, expect, expectOnGround, expectPlaying, expectShown, heldPlayers, OPEN_MAP_TYPE, startTwoPlayerGame, test,
} from './game.js';

// Gives the page a controller that a test holds with holdPad(). It stands in for the
// browser's, which Playwright cannot press.
const addPad = (page) => page.addInitScript(() => {
  const pad = {
    index: 0, connected: true, mapping: 'standard',
    axes: [0, 0, 0, 0], buttons: Array.from({ length: 17 }, () => ({ pressed: false, value: 0 })),
  };
  window.testPad = pad;
  navigator.getGamepads = () => [pad];
});

// Holds these axes and buttons and nothing else, until the game has read them
const holdPad = (page, { axes = {}, buttons = [] } = {}) => page.evaluate((held) => new Promise((resolve) => {
  window.testPad.axes = window.testPad.axes.map((_, i) => held.axes[i] ?? 0);
  window.testPad.buttons = window.testPad.buttons.map((_, i) => ({
    pressed: held.buttons.includes(i), value: Number(held.buttons.includes(i)),
  }));
  requestAnimationFrame(() => requestAnimationFrame(resolve));
}), { axes, buttons });

const RIGHT_TRIGGER = 7;

// Both pages have a controller, and only Alice's is used
const startGameWithPads = (newPlayerPage, gameOptions) => startTwoPlayerGame(async () => {
  const page = await newPlayerPage();
  await addPad(page);
  return page;
}, gameOptions);

const aliceX = async (page) => (await heldPlayers(page)).find(({ name }) => name === 'Alice').x;

test('a player who holds the left stick moves in the other browser', async ({ newPlayerPage }) => {
  const { alice, bob } = await startGameWithPads(newPlayerPage);
  await expectPlaying(alice);
  const startX = await aliceX(bob);
  const middleX = await bob.evaluate(() => window.gameInstance.canvasSizeX / 2);
  const direction = startX < middleX ? 1 : -1;

  await holdPad(alice, { axes: { 0: direction } });
  await expect.poll(async () => (await aliceX(bob) - startX) * direction).toBeGreaterThan(40);
  await holdPad(alice);
});

test('a player kills another with the right stick and the right trigger', async ({ newPlayerPage }) => {
  const { alice, bob } = await startGameWithPads(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds' });
  await expectPlaying(alice);
  await expectOnGround(alice);

  const { angle } = await aimAt(alice, 'Alice', 'Bob');
  const axes = { 2: Math.cos(angle), 3: Math.sin(angle) };
  await holdPad(alice, { axes });
  await holdPad(alice, { axes, buttons: [RIGHT_TRIGGER] });
  await alice.waitForTimeout(DRAW_MS);
  await holdPad(alice, { axes });

  await expectShown([alice, bob], 'Alice wins the round', 'Alice  1', 'Bob  0');
});

test('the game page tells a player how to use an Xbox controller', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice');
  // Shown without opening the controls: a controller does nothing until it is connected
  await expect(alice.getByText('press any button on it to connect it')).toBeVisible();

  const instructions = alice.locator('.instructions');
  await instructions.getByText('Controls', { exact: true }).click();
  for (const text of [
    'Left stick or D-pad to move, up to jump, and down to fall fast', 'A also jumps, LB or X to dash',
    'Right stick to aim, hold and release RT to shoot arrows', 'LT or B catches an arrow, or cancels a shot while drawing',
    'View switches teams, as T does',
  ]) {
    await expect(instructions.getByText(text)).toBeVisible();
  }
});

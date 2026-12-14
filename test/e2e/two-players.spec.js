import { test as base, expect } from '@playwright/test';

// Its spawn points all have open ground towards the middle of the map
const MAP_TYPE = 'tower_1';

const test = base.extend({
  // Opens a page for another player, in a browser context of its own. Playwright
  // does not close such contexts, and an open one would keep its game running
  // during the next test.
  newPlayerPage: async ({ browser }, use) => {
    const contexts = [];
    await use(async () => {
      const context = await browser.newContext();
      contexts.push(context);
      return context.newPage();
    });
    await Promise.all(contexts.map(context => context.close()));
  },
});

// Creates a game in the lobby and returns the room code and password it displays
async function createGame(page, playerName) {
  await page.goto('/');
  await page.getByRole('button', { name: 'Create New Game' }).click();
  await page.getByLabel('Room Name').fill('Browser test');
  await page.getByLabel('Your Name').fill(playerName);
  await page.getByLabel('Select Map').selectOption(MAP_TYPE);
  await expect(page.getByLabel('Item drops')).toBeChecked();
  const request = page.waitForRequest(request => request.method() === 'POST' && request.url().endsWith('/api/createGame'));
  await page.getByRole('button', { name: 'Start Game' }).click();
  expect((await request).postDataJSON().itemDrops).toBe(true);

  await expectInGame(page, playerName);
  return {
    code: await page.locator('p', { hasText: 'Room Code:' }).locator('strong').innerText(),
    password: await page.locator('p', { hasText: 'Password:' }).locator('strong').innerText(),
  };
}

async function fillJoinForm(page, playerName, { code, password }) {
  await page.goto('/');
  await page.getByRole('button', { name: 'Join Existing Game' }).click();
  await page.getByLabel('Room Code').fill(code);
  await page.getByLabel('Room Password').fill(password);
  await page.getByLabel('Your Name').fill(playerName);
}

const submitJoinForm = (page) => page.getByRole('button', { name: 'Join Game', exact: true }).click();

// The game page shows the player's name once the server has accepted its connection
async function expectInGame(page, playerName) {
  await expect(page).toHaveURL(/\/game\?/);
  await expect(page.getByText(`Player Name: ${playerName}`)).toBeVisible();
}

async function startTwoPlayerGame(newPlayerPage) {
  const alice = await newPlayerPage();
  const bob = await newPlayerPage();
  const room = await createGame(alice, 'Alice');
  await fillJoinForm(bob, 'Bob', room);
  await submitJoinForm(bob);
  await expectInGame(bob, 'Bob');
  await expectPlayers(alice, ['Alice', 'Bob']);
  await expectPlayers(bob, ['Alice', 'Bob']);
  return { alice, bob };
}

// The players the game client in this page holds, as the server last sent them
const heldPlayers = (page) => page.evaluate(() =>
  Object.values(window.gameInstance.gameStateManager.gameObjects)
    .map(object => object.serverState)
    .filter(state => state.objectType === 'player')
    .map(({ name, x }) => ({ name, x }))
    .sort((a, b) => a.name.localeCompare(b.name)));

async function expectPlayers(page, names) {
  await expect.poll(async () => (await heldPlayers(page)).map(player => player.name)).toEqual(names);
}

const playerX = async (page, name) => (await heldPlayers(page)).find(player => player.name === name)?.x;

// Reports, for each player, whether the canvas is opaque at its centre and
// whether the area around it differs from the backdrop and blocks alone. The
// backdrop is opaque everywhere, so the first check alone would pass with no
// player drawn.
const drawnPlayers = (page) => page.evaluate(() => new Promise((resolve) => {
  // The game requested its callback for this frame first, so it has already
  // drawn when this one runs
  requestAnimationFrame((timestamp) => {
    const { canvas, ctx, canvasSizeX, canvasSizeY, gameStateManager } = window.gameInstance;
    const objects = Object.values(gameStateManager.gameObjects);

    const background = document.createElement('canvas');
    background.width = canvas.width;
    background.height = canvas.height;
    const backgroundCtx = background.getContext('2d');
    backgroundCtx.setTransform(ctx.getTransform());
    const blocks = objects.filter(object => object.serverState.objectType === 'block');
    gameStateManager.blockLayer.render(backgroundCtx, blocks, canvasSizeX, canvasSizeY);

    const players = objects.filter(object => object.serverState.objectType === 'player');
    resolve(players.map((player) => {
      const { predictedX, predictedY } = player.interpPosition(timestamp);
      const centre = ctx.getTransform().transformPoint({ x: predictedX, y: predictedY });
      const [x, y] = [Math.floor(centre.x), Math.floor(centre.y)];
      const area = [x - 5, y - 5, 11, 11];
      const shown = ctx.getImageData(...area).data;
      const behind = backgroundCtx.getImageData(...area).data;
      return {
        name: player.serverState.name,
        centreIsOpaque: ctx.getImageData(x, y, 1, 1).data[3] > 0,
        differsFromBackground: shown.some((value, i) => value !== behind[i]),
      };
    }).sort((a, b) => a.name.localeCompare(b.name)));
  });
}));

test('a second player joins with the displayed code and password, and both see both players', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage);

  for (const page of [alice, bob]) {
    await expect.poll(() => drawnPlayers(page)).toEqual([
      { name: 'Alice', centreIsOpaque: true, differsFromBackground: true },
      { name: 'Bob', centreIsOpaque: true, differsFromBackground: true },
    ]);
  }
});

test('a player who holds a movement key moves in the other browser', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage);
  const startX = await playerX(bob, 'Alice');
  const middleX = await bob.evaluate(() => window.gameInstance.canvasSizeX / 2);
  const [key, direction] = startX < middleX ? ['d', 1] : ['a', -1];

  await alice.keyboard.down(key);
  await expect.poll(async () => (await playerX(bob, 'Alice') - startX) * direction).toBeGreaterThan(40);
  await alice.keyboard.up(key);
});

test('a wrong password shows an error in the lobby, and the right one then joins', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  const bob = await newPlayerPage();
  const { code, password } = await createGame(alice, 'Alice');

  await fillJoinForm(bob, 'Bob', { code, password: `${password}-wrong` });
  await submitJoinForm(bob);
  await expect(bob.getByText('Failed to connect to server')).toBeVisible();
  await expect(bob).toHaveURL('/');
  await expect(bob.getByRole('button', { name: 'Join Game', exact: true })).toBeEnabled();

  // The same form with only the password changed, so the password was the cause
  await bob.getByLabel('Room Password').fill(password);
  await submitJoinForm(bob);
  await expectInGame(bob, 'Bob');
  await expectPlayers(bob, ['Alice', 'Bob']);
});

test('mute, reload and unmute', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice');
  const mute = alice.getByRole('button', { name: 'Mute (M)', exact: true });
  const unmute = alice.getByRole('button', { name: 'Unmute (M)', exact: true });
  const isMuted = () => alice.evaluate(() => window.gameInstance.isMuted());
  const reload = async () => {
    await alice.reload();
    await expectInGame(alice, 'Alice');
  };
  await expect(mute).toBeVisible();

  await alice.keyboard.press('m');
  await expect(unmute).toBeVisible();
  await reload();
  await expect(unmute).toBeVisible();
  expect(await isMuted()).toBe(true);

  await unmute.click();
  await expect(mute).toBeVisible();
  await reload();
  await expect(mute).toBeVisible();
  expect(await isMuted()).toBe(false);
});

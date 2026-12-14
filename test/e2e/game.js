import { test as base, expect } from '@playwright/test';

// Its spawn points all have open ground towards the middle of the map
const DEFAULT_MAP_TYPE = 'tower_1';

export const test = base.extend({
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

export async function openCreateForm(page) {
  await page.goto('/');
  await page.getByRole('button', { name: 'Create New Game' }).click();
}

// Creates a game in the lobby and returns the room code and password it displays. firstTo
// is the label of an option of that field, which is left alone without one
export async function createGame(page, playerName, { mapType = DEFAULT_MAP_TYPE, firstTo } = {}) {
  await openCreateForm(page);
  await page.getByLabel('Room Name').fill('Browser test');
  await page.getByLabel('Your Name').fill(playerName);
  await page.getByLabel('Select Map').selectOption(mapType);
  if (firstTo) await page.getByLabel('First to').selectOption(firstTo);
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

export async function fillJoinForm(page, playerName, { code, password }) {
  await page.goto('/');
  await page.getByRole('button', { name: 'Join Existing Game' }).click();
  await page.getByLabel('Room Code').fill(code);
  await page.getByLabel('Room Password').fill(password);
  await page.getByLabel('Your Name').fill(playerName);
}

export const submitJoinForm = (page) => page.getByRole('button', { name: 'Join Game', exact: true }).click();

// The game page shows the player's name once the server has accepted its connection
export async function expectInGame(page, playerName) {
  await expect(page).toHaveURL(/\/game\?/);
  await expect(page.getByText(`Player Name: ${playerName}`)).toBeVisible();
}

export async function startTwoPlayerGame(newPlayerPage, gameOptions) {
  const alice = await newPlayerPage();
  const bob = await newPlayerPage();
  const room = await createGame(alice, 'Alice', gameOptions);
  await fillJoinForm(bob, 'Bob', room);
  await submitJoinForm(bob);
  await expectInGame(bob, 'Bob');
  await expectPlayers(alice, ['Alice', 'Bob']);
  await expectPlayers(bob, ['Alice', 'Bob']);
  return { alice, bob };
}

// The players the game client in this page holds, as the server last sent them
export const heldPlayers = (page) => page.evaluate(() =>
  Object.values(window.gameInstance.gameStateManager.gameObjects)
    .map(object => object.serverState)
    .filter(state => state.objectType === 'player')
    .map(({ name, x, y, dead }) => ({ name, x, y, dead }))
    .sort((a, b) => a.name.localeCompare(b.name)));

export async function expectPlayers(page, names) {
  await expect.poll(async () => (await heldPlayers(page)).map(player => player.name)).toEqual(names);
}

export { expect };

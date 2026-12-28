import { test as base, expect } from '@playwright/test';

// Its spawn points all have open ground towards the middle of the map
const DEFAULT_MAP_TYPE = 'tower_1';

// One floor in the middle with nothing on it, from x=160 to 640, and four spawn points in a row above it
export const OPEN_MAP_TYPE = 'default';
// Where the centre of a player that stands on that floor is
export const OPEN_MAP_GROUND_Y = 280;

// The server's arrow at full charge, in game pixels and seconds
const ARROW_SPEED = 800;
const ARROW_GRAVITY = 400;
const FULL_CHARGE_MS = 800;

// How long to draw for a shot at full charge, well before it breaks
export const DRAW_MS = FULL_CHARGE_MS + 200;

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

export const clickCreateNewGame = (page) => page.getByRole('button', { name: 'Create New Game' }).click();

export async function openCreateForm(page) {
  await page.goto('/');
  await clickCreateNewGame(page);
}

// The window of advanced options of the create form. Also a hidden one: Escape hides the window
// before the page removes it, and getByRole finds it until then
export const advancedOptions = (page) => page.getByRole('dialog', { name: 'Advanced options', includeHidden: true });

export async function openAdvancedOptions(page) {
  await page.getByRole('button', { name: 'Advanced options' }).click();
  await expect(advancedOptions(page)).toBeVisible();
}

// Presses OK, which applies the window's choices and closes it
export async function applyAdvancedOptions(page) {
  await advancedOptions(page).getByRole('button', { name: 'OK', exact: true }).click();
  await expect(advancedOptions(page)).toHaveCount(0);
}

// Presses Cancel, which drops the window's choices and closes it
export async function cancelAdvancedOptions(page) {
  await advancedOptions(page).getByRole('button', { name: 'Cancel' }).click();
  await expect(advancedOptions(page)).toHaveCount(0);
}

// Presses Close, the one button of the window for a player that is not the game master
export async function closeAdvancedOptions(page) {
  await advancedOptions(page).getByRole('button', { name: 'Close' }).click();
  await expect(advancedOptions(page)).toHaveCount(0);
}

// Fills in the opened create form. firstTo, teams and items are labels of options of those fields,
// which are left alone without one. A new map every round is off unless mapRotation asks for it, as
// the tests rely on their map. featuresOff are the labels of optional features to untick. Map
// rotation, sudden death, items and the features are in the window of advanced options, which is
// closed again with OK
export async function fillCreateForm(page, playerName, { mapType = DEFAULT_MAP_TYPE, firstTo, mapRotation = false, suddenDeath = false, teams, items, featuresOff = [] } = {}) {
  await page.getByLabel('Room Name').fill('Browser test');
  await page.getByLabel('Your Name').fill(playerName);
  await page.getByLabel('Select Map').selectOption(mapType);
  // Before firstTo, which disables them for free play
  await openAdvancedOptions(page);
  await page.getByLabel('New map every round').setChecked(mapRotation);
  if (suddenDeath) await page.getByLabel('Sudden death').check();
  if (items) await page.getByLabel('Items', { exact: true }).selectOption(items);
  for (const label of featuresOff) await page.getByLabel(label, { exact: true }).uncheck();
  await applyAdvancedOptions(page);
  if (teams) await page.getByLabel('Teams').selectOption(teams);
  if (firstTo) await page.getByLabel('First to').selectOption(firstTo);
}

// Submits the create form that Alice filled in, and returns what the lobby asked the server for,
// which has to accept it. A window of advanced options that is open is closed with OK first
export async function startedRequest(page) {
  if (await advancedOptions(page).isVisible()) await applyAdvancedOptions(page);
  const request = page.waitForRequest(request => request.method() === 'POST' && request.url().endsWith('/api/createGame'));
  await page.getByRole('button', { name: 'Start Game' }).click();
  const json = (await request).postDataJSON();
  await expectInGame(page, 'Alice');
  return json;
}

// Submits the opened create form
export async function startGame(page, playerName, options) {
  await fillCreateForm(page, playerName, options);
  await page.getByRole('button', { name: 'Start Game' }).click();
  await expectInGame(page, playerName);
}

// Creates a game in the lobby and returns the room code and password it displays
export async function createGame(page, playerName, options) {
  await openCreateForm(page);
  await startGame(page, playerName, options);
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

// The game page's window of settings has the name of the create form's window of advanced options
export async function openRoomSettings(page) {
  await page.getByRole('button', { name: 'Settings', exact: true }).click();
  await expect(advancedOptions(page)).toBeVisible();
}

// The room's settings, those that wait for the next round and the match as the game client in this
// page holds them
export const heldRoom = (page) => page.evaluate(() => {
  const { settings, pendingSettings, match } = window.gameInstance.gameStateManager;
  return { settings, pendingSettings, phase: match?.phase ?? null, roundsToWin: match?.roundsToWin ?? null };
});

// Alice creates a match on the open map without items, makes it a match of one round in the window
// of settings, and Bob joins. options are more options of the create form, as teams
export async function startOneRoundMatch(newPlayerPage, options = {}) {
  const alice = await newPlayerPage();
  const bob = await newPlayerPage();
  const room = await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', items: 'No items', ...options });
  await openRoomSettings(alice);
  await advancedOptions(alice).getByLabel('First to').selectOption('1 round');
  await applyAdvancedOptions(alice);
  await expect.poll(async () => (await heldRoom(alice)).settings?.roundsToWin).toBe(1);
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

// The points of the blocks the game client in this page holds, and the theme it draws them with
export const heldMap = (page) => page.evaluate(() => {
  const { gameObjects, blockLayer } = window.gameInstance.gameStateManager;
  const blocks = Object.values(gameObjects)
    .map(object => object.serverState)
    .filter(state => state.objectType === 'block')
    .map(({ pts }) => JSON.stringify(pts))
    .sort();
  return { blocks, theme: blockLayer.theme };
});

// How many arrows and items the game client in this page holds
export const heldArrowsAndItems = (page) => page.evaluate(() =>
  Object.values(window.gameInstance.gameStateManager.gameObjects)
    .filter(object => ['arrow', 'item'].includes(object.serverState.objectType)).length);

export async function expectPlayers(page, names) {
  await expect.poll(async () => (await heldPlayers(page)).map(player => player.name)).toEqual(names);
}

const playerX = async (page, name) => (await heldPlayers(page)).find(player => player.name === name)?.x;

// The player in page moves as it holds a key, seen in the page watcher
export async function expectPlayerMoves(page, name, watcher = page) {
  await expect.poll(() => playerX(watcher, name)).toBeDefined();
  const startX = await playerX(watcher, name);
  const middleX = await watcher.evaluate(() => window.gameInstance.canvasSizeX / 2);
  const [key, direction] = startX < middleX ? ['d', 1] : ['a', -1];

  await page.keyboard.down(key);
  await expect.poll(async () => (await playerX(watcher, name) - startX) * direction).toBeGreaterThan(40);
  await page.keyboard.up(key);
}

// The countdown of the round is over, so that the players can act
export const expectPlaying = (page) =>
  expect.poll(() => page.evaluate(() => window.gameInstance.gameStateManager.match?.phase)).toBe('playing');

// The players of the open map spawn in the air, and both stand alive on the ground. Alive too:
// a dead player lies on the ground but cannot shoot.
export async function expectOnGround(page) {
  await expect.poll(async () => (await heldPlayers(page)).map(({ y, dead }) => ({ y: Math.round(y), dead })))
    .toEqual([{ y: OPEN_MAP_GROUND_Y, dead: false }, { y: OPEN_MAP_GROUND_Y, dead: false }]);
}

// Where shooter stands, and the angle at which its arrow at full charge hits target:
// as high above it as the arrow falls on its way. Both stand on the ground.
export async function aimAt(page, shooter, target) {
  const held = await heldPlayers(page);
  const [from, to] = [shooter, target].map(name => held.find(player => player.name === name));
  const distance = Math.abs(to.x - from.x);
  const elevation = Math.asin(distance * ARROW_GRAVITY / ARROW_SPEED ** 2) / 2;
  return { from, angle: Math.atan2(-Math.sin(elevation), Math.sign(to.x - from.x) * Math.cos(elevation)) };
}

// Points the mouse of shooter, the player of page, at target and shoots at full charge. Both
// stand on the ground.
export async function shoot(page, shooter, target) {
  const { from, angle } = await aimAt(page, shooter, target);
  const mouse = await page.evaluate(({ x, y }) => {
    const { canvas, canvasSizeX, canvasSizeY } = window.gameInstance;
    const rect = canvas.getBoundingClientRect();
    return {
      x: rect.left + canvas.clientLeft + x * canvas.clientWidth / canvasSizeX,
      y: rect.top + canvas.clientTop + y * canvas.clientHeight / canvasSizeY,
    };
  }, { x: from.x + 300 * Math.cos(angle), y: from.y + 300 * Math.sin(angle) });

  await page.mouse.move(mouse.x, mouse.y);
  await page.mouse.down();
  await page.waitForTimeout(DRAW_MS);
  await page.mouse.up();
}

// The texts the game draws in one frame
export const shownTexts = (page) => page.evaluate(() => new Promise((resolve) => {
  const { ctx } = window.gameInstance;
  const texts = [];
  // The game has requested its callback for this frame and the next one before these run
  requestAnimationFrame(() => {
    ctx.fillText = function (text, ...args) {
      texts.push(text);
      CanvasRenderingContext2D.prototype.fillText.call(this, text, ...args);
    };
    requestAnimationFrame(() => {
      delete ctx.fillText;
      resolve(texts);
    });
  });
}));

// Both pages show the texts. They are checked at once, since the result of a round is
// shown for 3 s only
export const expectShown = (pages, ...texts) => Promise.all(pages.map(page =>
  expect.poll(() => shownTexts(page), { intervals: [100] }).toEqual(expect.arrayContaining(texts))));

// Opens a page for a spectator of the room
export async function joinAsSpectator(newPlayerPage, name, room) {
  const page = await newPlayerPage();
  await fillJoinForm(page, name, room);
  await page.getByLabel('Join as spectator').check();
  await submitJoinForm(page);
  await expect(page.getByText('You are spectating')).toBeVisible();
  return page;
}

// The button that opens the window of bots and teams, and that window. Both are named after what
// the window has: "Bots", "Teams" or "Bots and teams". The page behind an open window is inert, so
// the button is looked for in the hidden elements too
const BOTS_TEAMS = /^(Bots|Teams|Bots and teams)$/;
export const botsTeamsButton = (page) => page.getByRole('button', { name: BOTS_TEAMS, includeHidden: true });
export const botsTeamsWindow = (page) => page.getByRole('dialog', { name: BOTS_TEAMS });

export async function openBotsTeams(page) {
  await botsTeamsButton(page).click();
  await expect(botsTeamsWindow(page)).toBeVisible();
}

export async function closeBotsTeams(page) {
  await botsTeamsWindow(page).getByRole('button', { name: 'Close', exact: true }).click();
  await expect(botsTeamsWindow(page)).toHaveCount(0);
}

// The button and the window it opens have this name
export async function expectBotsTeamsNamed(page, name) {
  await expect(botsTeamsButton(page)).toHaveText(name);
  await inBotsTeams(page, () => expect(page.getByRole('dialog', { name, exact: true })).toBeVisible());
}

// Runs action with the window open, and closes it again if it was closed before
export async function inBotsTeams(page, action) {
  const wasOpen = await botsTeamsWindow(page).isVisible();
  if (!wasOpen) await openBotsTeams(page);
  await action();
  if (!wasOpen) await closeBotsTeams(page);
}

// The "Bots" section of the window of bots and teams
export const botsSection = (page) => page.getByRole('region', { name: 'Bots' });
export const addButton = (page) => page.getByRole('button', { name: 'Add bot' });
export const difficultyChoice = (page) => page.getByRole('combobox', { name: 'Difficulty' });
export const removeButton = (page, name) => page.getByRole('button', { name: `Remove ${name}` });

// The names the "Bots" section lists, in the open window
export const listedBots = (page) => botsSection(page).getByRole('listitem').locator('strong');

export async function expectListed(page, names, options) {
  await inBotsTeams(page, () => expect(listedBots(page)).toHaveText(names, options));
}

// Clicks "Add bot" in the window of bots and teams and waits until the bot is listed and in the game. name has the mark of the chosen
// difficulty, which is (M) until another is picked
export async function addBotWithButton(page, name, players) {
  await inBotsTeams(page, async () => {
    await addButton(page).click();
    await expect(listedBots(page).filter({ hasText: name })).toHaveCount(1);
  });
  await expectPlayers(page, players);
}

// Clicks "Remove" of the bot named name
export const removeBotWithButton = (page, name) => inBotsTeams(page, () => removeButton(page, name).click());

// Picks the difficulty of the next bot
export const chooseDifficulty = (page, label) => inBotsTeams(page, () => difficultyChoice(page).selectOption(label));

// Waits until each player has walked, as the game client of the page holds it. Bots that fight each
// other die, stand and start a new round often, so where they are at two moments says little: this
// adds up how far each walks. A fall from a spawn point is straight down and changes no x, and a
// step too long for a walk is a respawn
export async function expectWalk(page, names) {
  await page.evaluate(() => {
    const last = {};
    window.walked = {};
    setInterval(() => {
      for (const { serverState } of Object.values(window.gameInstance.gameStateManager.gameObjects)) {
        if (serverState.objectType !== 'player') continue;
        const { name, x } = serverState;
        const step = Math.abs(x - (last[name] ?? x));
        if (step < 60) window.walked[name] = (window.walked[name] ?? 0) + step;
        last[name] = x;
      }
    }, 20);
  });
  for (const name of names) {
    await expect.poll(() => page.evaluate((name) => window.walked[name] ?? 0, name), { timeout: 30_000 }).toBeGreaterThan(20);
  }
}

// The end of the dash cooldown of a player, in sim ms, which a dash moves on
export const dashCooldownOf = (page, name) => page.evaluate((name) =>
  Object.values(window.gameInstance.gameStateManager.gameObjects)
    .map(object => object.serverState)
    .find(state => state.objectType === 'player' && state.name === name)?.dcd ?? 0, name);

export { expect };

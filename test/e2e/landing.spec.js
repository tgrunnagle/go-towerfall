import {
  advancedOptions, applyAdvancedOptions, cancelAdvancedOptions, createGame, expect, expectInGame, fillJoinForm, OPEN_MAP_TYPE,
  openAdvancedOptions, openCreateForm, startedRequest, startGame, submitJoinForm, test,
} from './game.js';

// The lobby tries a failed load of the maps three times, 1 s and then 2 s apart
const RETRIES_MS = 1000 + 2000;

const mapSelect = (page) => page.getByLabel('Select Map');
const mapError = (page) => page.getByText('Failed to load maps');
const retryButton = (page) => page.getByRole('button', { name: 'Retry' });
const formError = (page) => page.getByText('Please fill in all fields');

// Answers each request of the page for the maps with answer(route, n), n counting the requests
// from 1, and returns the count of them, which grows as they come
async function routeMaps(page, answer) {
  const requests = { count: 0 };
  await page.route('**/api/maps', (route) => {
    if (route.request().method() !== 'GET') return route.fallback();
    requests.count++;
    return answer(route, requests.count);
  });
  return requests;
}

const passThrough = (route) => route.fallback();
const abort = (route) => route.abort();

// The texts of the console messages of the page from now on
const recordConsole = (page) => {
  const messages = [];
  page.on('console', (message) => messages.push({ type: message.type(), text: message.text() }));
  return messages;
};

const mapLoadErrors = (messages) => messages.filter(({ text }) => text.startsWith('Error loading maps:'));

test('two failed loads of the maps are tried again, and a game is created on a chosen map', async ({ page }) => {
  const messages = recordConsole(page);
  const requests = await routeMaps(page, (route, n) => (n <= 2 ? abort(route) : passThrough(route)));
  await openCreateForm(page);
  // While it tries again the select says so, and no error shows
  await expect(mapSelect(page)).toHaveText('Loading maps...');
  await expect(mapSelect(page)).toBeDisabled();
  await expect.poll(() => requests.count).toBe(2);
  await expect(mapError(page)).toHaveCount(0);

  await expect(mapSelect(page).locator(`option[value="${OPEN_MAP_TYPE}"]`)).toBeAttached();
  await expect(mapSelect(page)).not.toContainText('Loading maps...');
  await expect(mapError(page)).toHaveCount(0);
  expect(requests.count).toBe(3);
  expect(mapLoadErrors(messages)).toHaveLength(2);
  await startGame(page, 'Alice', { mapType: OPEN_MAP_TYPE });
});

test('after three failed loads the maps show an error, and Retry loads them again, tries included', async ({ page }) => {
  const messages = recordConsole(page);
  let answer = abort;
  const requests = await routeMaps(page, (route) => answer(route));
  await openCreateForm(page);
  await expect(mapError(page)).toBeVisible({ timeout: RETRIES_MS + 10_000 });
  await expect(retryButton(page)).toBeVisible();
  expect(requests.count).toBe(3);
  expect(mapLoadErrors(messages)).toHaveLength(3);

  // Retry tries three times too, and shows no error while it does
  await retryButton(page).click();
  await expect(mapError(page)).toHaveCount(0);
  await expect(mapSelect(page)).toHaveText('Loading maps...');
  await expect(mapError(page)).toBeVisible({ timeout: RETRIES_MS + 10_000 });
  expect(requests.count).toBe(6);
  expect(mapLoadErrors(messages)).toHaveLength(6);

  answer = passThrough;
  await retryButton(page).click();
  await expect(mapSelect(page).locator(`option[value="${OPEN_MAP_TYPE}"]`)).toBeAttached();
  await expect(mapSelect(page)).toBeEnabled();
  await expect(mapError(page)).toHaveCount(0);
  await expect(retryButton(page)).toHaveCount(0);
  expect(requests.count).toBe(7);
});

for (const [status, tries] of [[404, 1], [503, 3]]) {
  test(`a ${status} from the maps is tried ${tries === 1 ? 'once' : `${tries} times`}, then shows the error and Retry`, async ({ page }) => {
    const requests = await routeMaps(page, (route) =>
      route.fulfill({ status, json: { error: 'No maps here' }, headers: { 'Access-Control-Allow-Origin': '*' } }));
    await openCreateForm(page);
    await expect(mapError(page)).toBeVisible({ timeout: RETRIES_MS + 10_000 });
    await expect(retryButton(page)).toBeVisible();
    // Long enough for a retry that should not come
    await page.waitForTimeout(1500);
    expect(requests.count).toBe(tries);
  });
}

test('the error of the maps and the error of the create form are kept apart, and Join shows neither', async ({ page }) => {
  await routeMaps(page, abort);
  await openCreateForm(page);
  await expect(mapError(page)).toBeVisible({ timeout: RETRIES_MS + 10_000 });

  // Without a map the create form fails with its own error, and the error of the maps stays
  await page.getByLabel('Room Name').fill('Browser test');
  await page.getByLabel('Your Name').fill('Alice');
  await page.getByRole('button', { name: 'Start Game' }).click();
  await expect(formError(page)).toBeVisible();
  await expect(mapError(page)).toBeVisible();
  await expect(retryButton(page)).toBeVisible();

  await page.getByRole('button', { name: 'Join Existing Game' }).click();
  await expect(page.getByLabel('Room Code')).toBeVisible();
  await expect(mapError(page)).toHaveCount(0);
  await expect(retryButton(page)).toHaveCount(0);
});

test('leaving the lobby while a retry waits sends no more requests for the maps', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  const room = await createGame(alice, 'Alice');

  const bob = await newPlayerPage();
  const messages = recordConsole(bob);
  const requests = await routeMaps(bob, abort);
  // Bob's time stands still, so the retry after the first failed load waits until he has left
  const start = Date.now();
  await bob.clock.install({ time: start });
  await bob.clock.pauseAt(start);
  await fillJoinForm(bob, 'Bob', room);
  await expect.poll(() => mapLoadErrors(messages).length).toBe(1);
  await submitJoinForm(bob);
  await expect(bob).toHaveURL(/\/game\?/);
  await bob.clock.resume();
  await expectInGame(bob, 'Bob');

  // Longer than every retry would take
  await bob.waitForTimeout(RETRIES_MS + 500);
  expect(requests.count).toBe(1);
  expect(mapLoadErrors(messages)).toHaveLength(1);
});

test('a load of the maps that fails after leaving the lobby is dropped, and starts no retry', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  const room = await createGame(alice, 'Alice');

  const bob = await newPlayerPage();
  const messages = recordConsole(bob);
  // The first request waits until it is let go
  let held;
  const heldRequest = new Promise((resolve) => { held = resolve; });
  const requests = await routeMaps(bob, (route) => held(route));
  await fillJoinForm(bob, 'Bob', room);
  const route = await heldRequest;
  await submitJoinForm(bob);
  await expectInGame(bob, 'Bob');

  // It fails once the lobby is gone: nothing is logged, and no retry is sent
  await route.abort();
  await bob.waitForTimeout(RETRIES_MS + 500);
  expect(requests.count).toBe(1);
  expect(mapLoadErrors(messages)).toEqual([]);
});

// The line under the button of the window of advanced options
const advancedSummary = (page) => page.locator('#advanced-summary');

// The request of the create form with the names filled in and every other field as it is at first
const DEFAULT_REQUEST = {
  playerName: 'Alice', roomName: 'Browser test', mapType: 'tower_1', roundsToWin: 5,
  mapRotation: true, suddenDeath: false, teams: false, itemDrops: true, itemDropIntervalSec: 10,
};

// Opens the create form and fills in the names
async function openNamedCreateForm(page) {
  await openCreateForm(page);
  await page.getByLabel('Room Name').fill('Browser test');
  await page.getByLabel('Your Name').fill('Alice');
}

test('a feature turned off and cancelled, by the button or by Escape, is in neither the line nor the request', async ({ page }) => {
  await openNamedCreateForm(page);
  const spikes = advancedOptions(page).getByLabel('Spikes', { exact: true });
  await openAdvancedOptions(page);
  await spikes.uncheck();
  await cancelAdvancedOptions(page);
  await expect(advancedSummary(page)).toHaveText('Default settings');

  await openAdvancedOptions(page);
  await expect(spikes).toBeChecked();
  await spikes.uncheck();
  await page.keyboard.press('Escape');
  await expect(advancedOptions(page)).toHaveCount(0);
  await expect(advancedSummary(page)).toHaveText('Default settings');
  expect(await startedRequest(page)).toEqual(DEFAULT_REQUEST);
});

test('toggles a feature, cancels, reopens, toggles and presses OK, and the line and the request have it', async ({ page }) => {
  await openNamedCreateForm(page);
  const spikes = advancedOptions(page).getByLabel('Spikes', { exact: true });
  await openAdvancedOptions(page);
  await spikes.uncheck();
  await cancelAdvancedOptions(page);
  await expect(advancedSummary(page)).toHaveText('Default settings');

  await openAdvancedOptions(page);
  await expect(spikes).toBeChecked();
  await spikes.uncheck();
  await applyAdvancedOptions(page);
  await expect(advancedSummary(page)).toHaveText('1 setting changed');
  // The window opens again with the choices in effect
  await openAdvancedOptions(page);
  await expect(spikes).not.toBeChecked();
  await cancelAdvancedOptions(page);
  expect(await startedRequest(page)).toEqual({ ...DEFAULT_REQUEST, disabledFeatures: ['spikes'] });
});

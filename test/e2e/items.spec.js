import { expect, expectInGame, fillCreateForm, openCreateForm, test } from './game.js';

const BOMB = { kind: 'bomb', type: 'arrow', name: 'Bomb', description: 'It explodes.' };
const TEAPOT = { kind: 'teapot', type: 'player', name: 'Teapot', description: 'Tea for one.' };

const itemsField = (page) => page.getByLabel('Items', { exact: true });
// Also a hidden one: Escape hides the window before the page removes it, and getByLabel finds it until then
const dialog = (page) => page.getByRole('dialog', { name: 'Items', includeHidden: true });
const cards = (page) => page.getByRole('group', { name: 'Items that drop' }).getByRole('button');
const card = (page, name) => dialog(page).getByRole('button', { name });
const closeDialog = (page) => dialog(page).getByRole('button', { name: 'Ok' }).click();
const expectOn = (page, name, on = true) => expect(card(page, name)).toHaveAttribute('aria-pressed', String(on));
const startButton = (page) => page.getByRole('button', { name: 'Start Game' });

async function openFilledForm(page) {
  await openCreateForm(page);
  await fillCreateForm(page, 'Alice');
}

// Makes the server's list of items this one
const serveItems = (page, items) => page.route('**/api/items', route =>
  route.fulfill({ json: { items }, headers: { 'Access-Control-Allow-Origin': '*' } }));

// Starts the game and returns what the lobby asked for about items. The server has to accept it
async function startedItems(page) {
  const request = page.waitForRequest(request => request.method() === 'POST' && request.url().endsWith('/api/createGame'));
  await startButton(page).click();
  const json = (await request).postDataJSON();
  await expectInGame(page, 'Alice');
  return Object.fromEntries(Object.entries(json).filter(([key]) => key.startsWith('item')));
}

test('the lobby offers all, none or selected items, and preselects all', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  await openFilledForm(page);
  await expect(itemsField(page).getByRole('option')).toHaveText(['All items', 'No items', 'Select items']);
  await expect(itemsField(page)).toHaveValue('all');
  await expect(dialog(page)).toHaveCount(0);
  expect(await startedItems(page)).toEqual({ itemDrops: true, itemDropIntervalSec: 10 });
});

test('a game without items', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  await openFilledForm(page);
  await itemsField(page).selectOption('No items');
  expect(await startedItems(page)).toEqual({ itemDrops: false });
});

test('a game with another item drop rate, which no items disables', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  await openFilledForm(page);
  const rate = page.getByLabel('Item Drop Rate');
  await expect(rate).toHaveValue('10');
  await rate.selectOption('Fast (5 seconds)');

  await itemsField(page).selectOption('No items');
  await expect(rate).toBeDisabled();
  await itemsField(page).selectOption('All items');
  await expect(rate).toBeEnabled();
  expect(await startedItems(page)).toEqual({ itemDrops: true, itemDropIntervalSec: 5 });
});

test('a game with every item of the server on', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  const response = page.waitForResponse(response => response.url().endsWith('/api/items'));
  await openFilledForm(page);
  const { items } = await (await response).json();
  expect(items.length).toBeGreaterThan(0);

  await itemsField(page).selectOption('Select items');
  await expect(cards(page)).toHaveCount(items.length);
  for (const { name, description } of items) {
    await expectOn(page, `${name} ${description}`);
  }
  await closeDialog(page);
  expect(await startedItems(page)).toEqual({ itemDrops: true, itemDropIntervalSec: 10, itemKinds: items.map(({ kind }) => kind) });
});

test('the window of items closes, and opens again when its option is picked again', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  await serveItems(page, [TEAPOT, BOMB]);
  await openFilledForm(page);
  await itemsField(page).selectOption('Select items');
  await card(page, 'Teapot').click();
  await expectOn(page, 'Teapot', false);

  await closeDialog(page);
  await expect(dialog(page)).toHaveCount(0);
  await expect(itemsField(page).locator('option:checked')).toHaveText('Selected items (1 of 2)');

  await itemsField(page).selectOption('Select items');
  await expectOn(page, 'Teapot', false);
  await expectOn(page, 'Bomb');
  await page.keyboard.press('Escape');
  await expect(dialog(page)).toHaveCount(0);

  await itemsField(page).selectOption('Select items');
  await expect(dialog(page)).toBeVisible();
});

test('a game with some items on, which another option does not forget', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  await serveItems(page, [TEAPOT, BOMB]);
  await openFilledForm(page);
  await itemsField(page).selectOption('Select items');
  await expect(cards(page)).toHaveCount(2);
  await card(page, 'Teapot').click();
  await closeDialog(page);

  for (const other of ['No items', 'All items']) {
    await itemsField(page).selectOption(other);
    await expect(dialog(page)).toHaveCount(0);
    await itemsField(page).selectOption('Select items');
    await expectOn(page, 'Teapot', false);
    await expectOn(page, 'Bomb');
    await closeDialog(page);
  }
  expect(await startedItems(page)).toEqual({ itemDrops: true, itemDropIntervalSec: 10, itemKinds: ['bomb'] });
});

test('with every item off no game can be started', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  await serveItems(page, [TEAPOT, BOMB]);
  await openFilledForm(page);
  let created = 0;
  page.on('request', (request) => { if (request.url().endsWith('/api/createGame')) created++; });
  const hint = page.getByText('Pick at least one item, or choose "No items"');

  await itemsField(page).selectOption('Select items');
  await card(page, 'Teapot').click();
  await expect(hint).toHaveCount(0);
  await card(page, 'Bomb').click();
  await expect(dialog(page).getByText('Pick at least one item')).toBeVisible();
  await closeDialog(page);
  await expect(startButton(page)).toBeDisabled();
  await expect(hint).toBeVisible();
  await page.getByLabel('Your Name').press('Enter');
  expect(created).toBe(0);

  await itemsField(page).selectOption('Select items');
  await card(page, 'Bomb').click();
  await closeDialog(page);
  await expect(startButton(page)).toBeEnabled();
  await itemsField(page).selectOption('No items');
  expect(await startedItems(page)).toEqual({ itemDrops: false });
});

for (const [option, request] of [['All items', { itemDrops: true, itemDropIntervalSec: 10 }], ['No items', { itemDrops: false }]]) {
  test(`${option} works when the list of items cannot be loaded`, async ({ newPlayerPage }) => {
    const page = await newPlayerPage();
    await page.route('**/api/items', route => route.abort());
    await openFilledForm(page);
    await expect(page.getByText('The list of items could not be loaded')).toBeVisible();
    await expect(itemsField(page).getByRole('option', { name: 'Select items' })).toBeDisabled();
    await itemsField(page).selectOption(option);
    expect(await startedItems(page)).toEqual(request);
  });
}

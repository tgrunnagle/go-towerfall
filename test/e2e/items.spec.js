import { expect, expectInGame, fillCreateForm, openCreateForm, test } from './game.js';

const BOMB = { kind: 'bomb', type: 'arrow', name: 'Bomb', description: 'It explodes.' };
const TEAPOT = { kind: 'teapot', type: 'player', name: 'Teapot', description: 'Tea for one.' };

const itemsField = (page) => page.getByLabel('Items', { exact: true });
const ticks = (page) => page.getByRole('group', { name: 'Items that drop' }).getByRole('checkbox');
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
  await expect(ticks(page)).toHaveCount(0);
  expect(await startedItems(page)).toEqual({ itemDrops: true });
});

test('a game without items', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  await openFilledForm(page);
  await itemsField(page).selectOption('No items');
  expect(await startedItems(page)).toEqual({ itemDrops: false });
});

test('a game with every item of the server ticked', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  const response = page.waitForResponse(response => response.url().endsWith('/api/items'));
  await openFilledForm(page);
  const { items } = await (await response).json();
  expect(items.length).toBeGreaterThan(0);

  await itemsField(page).selectOption('Select items');
  await expect(ticks(page)).toHaveCount(items.length);
  for (const { name, description } of items) {
    const box = page.getByRole('checkbox', { name: `${name} ${description}` });
    await expect(box).toBeChecked();
  }
  expect(await startedItems(page)).toEqual({ itemDrops: true, itemKinds: items.map(({ kind }) => kind) });
});

test('a game with some items ticked, which another option does not forget', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  await serveItems(page, [TEAPOT, BOMB]);
  await openFilledForm(page);
  await itemsField(page).selectOption('Select items');
  await expect(ticks(page)).toHaveCount(2);
  await page.getByLabel('Teapot').uncheck();

  for (const other of ['No items', 'All items']) {
    await itemsField(page).selectOption(other);
    await expect(ticks(page)).toHaveCount(0);
    await itemsField(page).selectOption('Select items');
    await expect(page.getByLabel('Teapot')).not.toBeChecked();
    await expect(page.getByLabel('Bomb')).toBeChecked();
  }
  expect(await startedItems(page)).toEqual({ itemDrops: true, itemKinds: ['bomb'] });
});

test('with nothing ticked no game can be started', async ({ newPlayerPage }) => {
  const page = await newPlayerPage();
  await serveItems(page, [TEAPOT, BOMB]);
  await openFilledForm(page);
  let created = 0;
  page.on('request', (request) => { if (request.url().endsWith('/api/createGame')) created++; });
  const hint = page.getByText('Pick at least one item, or choose "No items"');

  await itemsField(page).selectOption('Select items');
  await page.getByLabel('Teapot').uncheck();
  await expect(startButton(page)).toBeEnabled();
  await expect(hint).toHaveCount(0);
  await page.getByLabel('Bomb').uncheck();
  await expect(startButton(page)).toBeDisabled();
  await expect(hint).toBeVisible();
  await page.getByLabel('Your Name').press('Enter');
  expect(created).toBe(0);

  await page.getByLabel('Bomb').check();
  await expect(startButton(page)).toBeEnabled();
  await page.getByLabel('Bomb').uncheck();
  await itemsField(page).selectOption('No items');
  expect(await startedItems(page)).toEqual({ itemDrops: false });
});

for (const [option, itemDrops] of [['All items', true], ['No items', false]]) {
  test(`${option} works when the list of items cannot be loaded`, async ({ newPlayerPage }) => {
    const page = await newPlayerPage();
    await page.route('**/api/items', route => route.abort());
    await openFilledForm(page);
    await expect(page.getByText('The list of items could not be loaded')).toBeVisible();
    await expect(itemsField(page).getByRole('option', { name: 'Select items' })).toBeDisabled();
    await itemsField(page).selectOption(option);
    expect(await startedItems(page)).toEqual({ itemDrops });
  });
}

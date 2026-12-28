import {
  advancedOptions, openRoomSettings,
  addBotWithButton, addButton, botsSection, botsTeamsButton, botsTeamsWindow, chooseDifficulty, closeBotsTeams, createGame, dashCooldownOf, difficultyChoice, expect, expectBotsTeamsNamed, expectInGame, expectListed,
  expectPlayerMoves, expectPlayers, expectPlaying, expectWalk, heldPlayers, joinAsSpectator, OPEN_MAP_TYPE, openBotsTeams, removeBotWithButton, removeButton,
  startTwoPlayerGame, test,
} from './game.js';

// The page asks for the list of bots every 10 s
const LIST_INTERVAL_MS = 10_000;

// Asks the server for a bot, as the player of the page
async function addBot(page, bot) {
  const query = new URL(page.url()).searchParams;
  const api = await page.evaluate(() => window.APP_CONFIG.BACKEND_API_URL);
  return page.request.post(`${api}/api/rooms/${query.get('roomId')}/bots`, {
    headers: { 'X-Player-Token': query.get('playerToken') },
    data: bot,
  });
}

test('a player adds a bot, sees it in the game, and it moves', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });

  const added = await addBot(alice, { botType: 'rule_based', playerName: 'Robot' });
  expect(await added.json()).toMatchObject({ success: true });
  await expectPlayers(alice, ['Alice', 'Robot']);

  // It falls from its spawn point straight down, so only a walk changes x. A bot near
  // Alice may stand and shoot. It follows her when she walks away, and walks to the
  // middle of the map once she is dead.
  const robotX = async () => (await heldPlayers(alice)).find(({ name }) => name === 'Robot').x;
  const startX = await robotX();
  await alice.keyboard.down('d');
  await expect.poll(async () => Math.abs(await robotX() - startX)).toBeGreaterThan(40);
  await alice.keyboard.up('d');
});

test('bots added by difficulty join with its mark in their names, and move', async ({ newPlayerPage }) => {
  // AC2.4 of #489
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });

  const hard = await addBot(alice, { difficulty: 'hard', playerName: 'Robot' });
  expect(hard.status()).toBe(200);
  expect(await hard.json()).toMatchObject({ success: true });
  await expectPlayers(alice, ['Alice', 'Robot (H)']);

  await expectMoves(alice, 'Robot (H)');

  const easy = await addBot(alice, { difficulty: 'easy' });
  expect(await easy.json()).toMatchObject({ success: true });
  await expectPlayers(alice, ['Alice', 'Bot (E)', 'Robot (H)']);
});

test('with the shipped models the choice offers every difficulty, and an unknown neural network bot is refused', async ({ newPlayerPage }) => {
  // AC1.2 of #490: the page asks for no models and offers no "Neural network" option. The Bot
  // Service ships one model per difficulty, generations 0 to 2, which the difficulty map plays
  const alice = await newPlayerPage();
  let modelRequests = 0;
  alice.on('request', (request) => {
    if (new URL(request.url()).pathname === '/api/botModels') modelRequests++;
  });
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });
  const api = await alice.evaluate(() => window.APP_CONFIG.BACKEND_API_URL);
  expect(await (await alice.request.get(`${api}/api/botModels`)).json()).toEqual({
    models: [0, 1, 2].map((generation) => ({ modelId: `ppo_gen_00${generation}`, generation })),
  });

  await openBotsTeams(alice);
  await expect(addButton(alice)).toBeVisible();
  await expect(difficultyChoice(alice)).toHaveValue('medium');
  await expect(difficultyChoice(alice).locator('option')).toHaveText(['Easy', 'Medium', 'Hard']);
  await expect(alice.locator('option', { hasText: 'Neural network' })).toHaveCount(0);
  await closeBotsTeams(alice);

  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bot 1 (M)']);
  await expectListed(alice, ['Bot 1 (M)']);

  const refused = await addBot(alice, { botType: 'neural_network', modelId: 'ppo_gen_003', playerName: 'Neural' });
  expect(refused.status()).toBe(400);
  const body = await refused.json();
  expect(body).toMatchObject({ success: false });
  expect(body.error).toContain('ppo_gen_003');
  await expectListed(alice, ['Bot 1 (M)']);
  await expectPlayers(alice, ['Alice', 'Bot 1 (M)']);
  expect(modelRequests).toBe(0);
});

test('only the game master adds bots, and the second player is one once the creator exits', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE });
  const refused = await addBot(bob, { botType: 'rule_based', playerName: 'Robot' });
  expect(refused.status()).toBe(403);
  expect(await refused.json()).toMatchObject({ success: false, error: 'Only the game master can do that' });

  await alice.getByRole('button', { name: 'Exit Game' }).click();
  await expect(bob.getByText('Game master: you')).toBeVisible();
  const added = await addBot(bob, { botType: 'rule_based', playerName: 'Robot' });
  expect(await added.json()).toMatchObject({ success: true });
  await expectPlayers(bob, ['Bob', 'Robot']);
});

// The x of a player, as the game client of the page holds it
const xOf = async (page, name) => (await heldPlayers(page)).find(player => player.name === name)?.x;

// The bot walks more than 40 px while the player of the page walks to the right. A bot of a
// difficulty plays a trained model, which may walk toward the player or away, so only the
// distance it covers is checked, not its direction.
async function expectMoves(page, name) {
  const startX = await xOf(page, name);
  await page.keyboard.down('d');
  await expect.poll(async () => Math.abs(await xOf(page, name) - startX)).toBeGreaterThan(40);
  await page.keyboard.up('d');
}

test('the game master adds a bot with a button, and it moves, and removes it', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });
  await expectListed(alice, []);

  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bot 1 (M)']);
  await expectListed(alice, ['Bot 1 (M)']);

  await expectMoves(alice, 'Bot 1 (M)');

  await removeBotWithButton(alice, 'Bot 1 (M)');
  await expectListed(alice, []);
  await expectPlayers(alice, ['Alice']);
});

test('the open window leaves the keys of the game to the game until a control in it is used', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });
  await openBotsTeams(alice);
  await expect(botsTeamsWindow(alice)).toBeFocused();
  await alice.keyboard.press('m');
  await expect.poll(() => alice.evaluate(() => window.gameInstance.isMuted())).toBe(true);
  // A choice with the focus would take H for Hard
  await alice.keyboard.press('h');
  await expect(difficultyChoice(alice)).toHaveValue('medium');
});

test('the window is called Bots, and closes for the other player once the last bot is gone', async ({ newPlayerPage }) => {
  // Bob's page asks for the list every 10 s, and the test waits for that three times
  test.setTimeout(60_000);
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE });
  await expectBotsTeamsNamed(alice, 'Bots');
  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bob', 'Bot 1 (M)']);
  await expect(botsTeamsButton(bob)).toBeVisible({ timeout: LIST_INTERVAL_MS + 2_000 });
  await expectBotsTeamsNamed(bob, 'Bots');
  await openBotsTeams(bob);

  await removeBotWithButton(alice, 'Bot 1 (M)');
  await expect(botsTeamsWindow(bob)).toHaveCount(0, { timeout: LIST_INTERVAL_MS + 2_000 });
  await expect(botsTeamsButton(bob)).toHaveCount(0);
  await expectPlayerMoves(bob, 'Bob');
  // It does not open by itself once there is a bot again
  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bob', 'Bot 1 (M)']);
  await expect(botsTeamsButton(bob)).toBeVisible({ timeout: LIST_INTERVAL_MS + 2_000 });
  await expect(botsTeamsWindow(bob)).toHaveCount(0);
});

test('the bots are in a window like that of the settings, one below the other', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });
  // Nothing of it is on the page itself
  await expect(addButton(alice)).toHaveCount(0);
  await expect(botsSection(alice)).toHaveCount(0);
  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bot 1 (M)']);
  await addBotWithButton(alice, 'Bot 2 (M)', ['Alice', 'Bot 1 (M)', 'Bot 2 (M)']);

  const frame = (dialog) => dialog.evaluate((element) => {
    const { borderImageSource, borderImageSlice, color, fontFamily } = getComputedStyle(element);
    return { borderImageSource, borderImageSlice, color, fontFamily };
  });
  await openRoomSettings(alice);
  const settingsFrame = await frame(advancedOptions(alice));
  expect(settingsFrame.borderImageSource).toContain('url(');
  await advancedOptions(alice).getByRole('button', { name: 'Cancel' }).click();

  await openBotsTeams(alice);
  expect(await frame(botsTeamsWindow(alice))).toEqual(settingsFrame);
  const [first, second] = await Promise.all(['Bot 1 (M)', 'Bot 2 (M)'].map(name =>
    botsSection(alice).getByRole('listitem').filter({ hasText: name }).boundingBox()));
  expect(second.y).toBeGreaterThanOrEqual(first.y + first.height);
  expect(second.x).toBe(first.x);
});

test('the game master picks the difficulty of each bot, whose name has its mark', async ({ newPlayerPage }) => {
  // AC1.1 of #490
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });

  // selectOption gives no focus by itself, as a click or a key of a player does
  await openBotsTeams(alice);
  await difficultyChoice(alice).focus();
  await expect(difficultyChoice(alice)).toBeFocused();
  await difficultyChoice(alice).selectOption('Hard');
  await expect(difficultyChoice(alice)).not.toBeFocused();
  await closeBotsTeams(alice);
  await addBotWithButton(alice, 'Bot 1 (H)', ['Alice', 'Bot 1 (H)']);
  await expectListed(alice, ['Bot 1 (H)']);

  await expectMoves(alice, 'Bot 1 (H)');

  // The choice keeps its value after an add, and the next number counts the marked name
  await openBotsTeams(alice);
  await expect(difficultyChoice(alice)).toHaveValue('hard');
  await difficultyChoice(alice).selectOption('Easy');
  await closeBotsTeams(alice);
  await addBotWithButton(alice, 'Bot 2 (E)', ['Alice', 'Bot 1 (H)', 'Bot 2 (E)']);
  await expectListed(alice, ['Bot 1 (H)', 'Bot 2 (E)']);
});

test('the other player sees the difficulty mark in the list, and no choice', async ({ newPlayerPage }) => {
  // AC1.3 of #490
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE });
  await chooseDifficulty(alice, 'Hard');
  await addBotWithButton(alice, 'Bot 1 (H)', ['Alice', 'Bob', 'Bot 1 (H)']);

  await expect(botsTeamsButton(bob)).toBeVisible({ timeout: LIST_INTERVAL_MS + 2_000 });
  await openBotsTeams(bob);
  await expectListed(bob, ['Bot 1 (H)']);
  await openBotsTeams(alice);
  await expect(difficultyChoice(alice)).toBeVisible();
  await expect(difficultyChoice(bob)).toHaveCount(0);
});

test('after a click on Add bot, Space dashes and adds no second bot', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  // Every add the page sends. A pressed button sends its request as the key is released
  let adds = 0;
  alice.on('request', (request) => {
    if (request.method() === 'POST' && /\/api\/rooms\/[^/]+\/bots$/.test(new URL(request.url()).pathname)) adds++;
  });
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });
  await openBotsTeams(alice);
  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bot 1 (M)']);
  await expect(addButton(alice)).not.toBeFocused();
  expect(adds).toBe(1);

  // The bot is the second player, so a round starts, and the server ignores a dash during its countdown
  await expectPlaying(alice);
  const before = await dashCooldownOf(alice, 'Alice');
  await alice.keyboard.press('Space');
  await expect.poll(() => dashCooldownOf(alice, 'Alice')).toBeGreaterThan(before);

  // The dash came from the server after the key was released, so a second add would have been sent by now
  expect(adds).toBe(1);

  // Escape gives the focus back to the button that opened the window, which Space must not press
  await alice.keyboard.press('Escape');
  await expect(botsTeamsWindow(alice)).toHaveCount(0);
  await expect(botsTeamsButton(alice)).not.toBeFocused();
  await alice.keyboard.press('Space');
  await expect(botsTeamsWindow(alice)).toHaveCount(0);
  await expectListed(alice, ['Bot 1 (M)']);
});

test('the bots after a reload, for the other player and a spectator, and for the next game master', async ({ newPlayerPage }) => {
  test.setTimeout(90_000);
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE });
  const room = {
    code: await alice.locator('p', { hasText: 'Room Code:' }).locator('strong').innerText(),
    password: await alice.locator('p', { hasText: 'Password:' }).locator('strong').innerText(),
  };
  const carol = await joinAsSpectator(newPlayerPage, 'Carol', room);

  // Others have no button for the window while there is no bot
  await expect(botsTeamsButton(alice)).toBeVisible();
  await expect(botsTeamsButton(bob)).toHaveCount(0);
  await expect(botsTeamsButton(carol)).toHaveCount(0);

  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bob', 'Bot 1 (M)']);
  await addBotWithButton(alice, 'Bot 2 (M)', ['Alice', 'Bob', 'Bot 1 (M)', 'Bot 2 (M)']);

  // The others ask for the list every 10 s, and have no buttons
  for (const page of [bob, carol]) {
    await expect(botsTeamsButton(page)).toBeVisible({ timeout: LIST_INTERVAL_MS + 2_000 });
    await openBotsTeams(page);
    await expectListed(page, ['Bot 1 (M)', 'Bot 2 (M)'], { timeout: LIST_INTERVAL_MS + 2_000 });
    await expect(addButton(page)).toHaveCount(0);
    await expect(difficultyChoice(page)).toHaveCount(0);
    await expect(botsSection(page).getByRole('button')).toHaveCount(0);
  }

  await alice.reload();
  await expectInGame(alice, 'Alice');
  await expectListed(alice, ['Bot 1 (M)', 'Bot 2 (M)']);
  await removeBotWithButton(alice, 'Bot 1 (M)');
  await expectListed(alice, ['Bot 2 (M)']);
  await expectPlayers(alice, ['Alice', 'Bob', 'Bot 2 (M)']);

  // Bob is the only candidate for the role
  await alice.getByRole('button', { name: 'Exit Game' }).click();
  await expect(bob.getByText('Game master: you')).toBeVisible();
  await expect(addButton(bob)).toBeVisible();
  await expect(difficultyChoice(bob)).toBeVisible();
  await expect(removeButton(bob, 'Bot 2 (M)')).toBeVisible();
  await expectListed(bob, ['Bot 2 (M)']);
  await expect(botsSection(carol).getByRole('button')).toHaveCount(0);
});

test('a spectator takes over a game of bots once the creator exits, and adds and removes bots while it watches', async ({ newPlayerPage }) => {
  // AC2.1 of #497
  test.setTimeout(90_000);
  const alice = await newPlayerPage();
  const room = await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });
  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bot 1 (M)']);
  const carol = await joinAsSpectator(newPlayerPage, 'Carol', room);
  await expect(carol.getByText('Game master: Alice')).toBeVisible();
  await openBotsTeams(carol);
  await expectListed(carol, ['Bot 1 (M)']);
  await expect(botsSection(carol).getByRole('button')).toHaveCount(0);
  await closeBotsTeams(carol);

  await alice.getByRole('button', { name: 'Exit Game' }).click();
  await expect(carol.getByText('Game master: you')).toBeVisible();
  await expect(carol.getByText('You are spectating')).toBeVisible();

  await addBotWithButton(carol, 'Bot 2 (M)', ['Bot 1 (M)', 'Bot 2 (M)']);
  await expectListed(carol, ['Bot 1 (M)', 'Bot 2 (M)']);
  await expectWalk(carol, ['Bot 1 (M)', 'Bot 2 (M)']);

  await removeBotWithButton(carol, 'Bot 1 (M)');
  await expectListed(carol, ['Bot 2 (M)']);
  await expectPlayers(carol, ['Bot 2 (M)']);
  await expect(carol.getByText('Game master: you')).toBeVisible();
  await expect(carol.getByText('You are spectating')).toBeVisible();
});

test('of two spectators one is the game master once the creator exits, and the other sees its name', async ({ newPlayerPage }) => {
  // AC3.1 of #497
  const alice = await newPlayerPage();
  const room = await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });
  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bot 1 (M)']);
  const watchers = [];
  for (const name of ['Carol', 'Dave']) {
    const page = await joinAsSpectator(newPlayerPage, name, room);
    await expect(page.getByText('Game master: Alice')).toBeVisible();
    watchers.push({ name, page });
  }

  await alice.getByRole('button', { name: 'Exit Game' }).click();
  // The role passes at random
  const you = ({ page }) => page.getByText('Game master: you');
  await expect(you(watchers[0]).or(watchers[0].page.getByText('Game master: Dave'))).toBeVisible();
  const [master, other] = await you(watchers[0]).isVisible() ? watchers : [...watchers].reverse();
  await expect(you(master)).toBeVisible();
  await expect(other.page.getByText(`Game master: ${master.name}`)).toBeVisible();
  for (const { page } of watchers) await openBotsTeams(page);
  await expect(addButton(master.page)).toBeVisible();
  await expect(addButton(other.page)).toHaveCount(0);
});

test('without the list of bots there is no Bots button, and the game goes on', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  let refused = 0;
  await alice.route('**/api/rooms/*/bots', async (route) => {
    if (route.request().method() !== 'GET') return route.fallback();
    refused++;
    return route.fulfill({
      status: 503, json: { success: false, error: 'Bot Service unavailable' }, headers: { 'Access-Control-Allow-Origin': '*' },
    });
  });
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });

  await expect.poll(() => refused).toBeGreaterThan(0);
  await expect(botsTeamsButton(alice)).toHaveCount(0);
  await expectPlayerMoves(alice, 'Alice');

  // It comes back with the list
  await alice.unroute('**/api/rooms/*/bots');
  await expect(botsTeamsButton(alice)).toBeVisible({ timeout: LIST_INTERVAL_MS + 2_000 });
});

test('a refused add shows the server\'s error, and the game goes on', async ({ newPlayerPage }) => {
  test.setTimeout(60_000);
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });
  const players = ['Alice'];
  for (const name of ['Bot 1 (M)', 'Bot 2 (M)', 'Bot 3 (M)', 'Bot 4 (M)']) {
    players.push(name);
    await addBotWithButton(alice, name, players);
  }

  // A game has at most 4 bots of the Bot Service
  await openBotsTeams(alice);
  await addButton(alice).click();
  await expect(botsSection(alice).getByRole('alert')).toHaveText('This game has the most bots it can have');
  await expectListed(alice, ['Bot 1 (M)', 'Bot 2 (M)', 'Bot 3 (M)', 'Bot 4 (M)']);
  await expect(addButton(alice)).toBeEnabled();

  // The bots play on. Alice may be dead by now, so she is not the one to move
  const positions = async () => JSON.stringify((await heldPlayers(alice)).filter(({ name }) => name !== 'Alice'));
  const before = await positions();
  await expect.poll(positions).not.toBe(before);
  await expectPlayers(alice, players);
});

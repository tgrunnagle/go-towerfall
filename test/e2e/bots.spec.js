import { createGame, expect, expectPlayers, heldPlayers, OPEN_MAP_TYPE, startTwoPlayerGame, test } from './game.js';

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

test('a player adds a neural network bot that plays a shipped model, and it moves', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE });

  const added = await addBot(alice, { botType: 'neural_network', modelId: 'ppo_gen_003', playerName: 'Neural' });
  expect(await added.json()).toMatchObject({ success: true });
  await expectPlayers(alice, ['Alice', 'Neural']);

  // Same check as the rule-based test above: a bot that only falls from its spawn changes
  // y but not x, so a bot whose policy does nothing fails it.
  const neuralX = async () => (await heldPlayers(alice)).find(({ name }) => name === 'Neural').x;
  const startX = await neuralX();
  await alice.keyboard.down('d');
  await expect.poll(async () => Math.abs(await neuralX() - startX)).toBeGreaterThan(40);
  await alice.keyboard.up('d');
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

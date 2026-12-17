import { createGame, expect, expectPlayers, heldPlayers, test } from './game.js';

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
  await createGame(alice, 'Alice');

  const added = await addBot(alice, { botType: 'rule_based', playerName: 'Robot' });
  expect(await added.json()).toMatchObject({ success: true });
  await expectPlayers(alice, ['Alice', 'Robot']);

  // Further than a fall from its spawn point, which is straight down
  const robotX = async () => (await heldPlayers(alice)).find(({ name }) => name === 'Robot').x;
  const startX = await robotX();
  await expect.poll(async () => Math.abs(await robotX() - startX)).toBeGreaterThan(40);
});

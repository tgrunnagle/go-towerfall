import {
  clickCreateNewGame, createGame, expect, expectPlayerMoves, expectPlayers, openCreateForm, startGame, startTwoPlayerGame, test,
} from './game.js';

// Lists the connections the page opens from now on, each with its URL, the types of the
// messages sent on it and whether it is closed
const recordConnections = (page) => {
  const connections = [];
  page.on('websocket', (webSocket) => {
    const connection = { url: new URL(webSocket.url()), sent: [], closed: false };
    connections.push(connection);
    webSocket.on('framesent', ({ payload }) => connection.sent.push(JSON.parse(payload).type));
    webSocket.on('close', () => { connection.closed = true; });
  });
  return connections;
};

const roomIdOf = (page) => new URL(page.url()).searchParams.get('roomId');

test('the lobby opens no connection, and a game opens one that names its room', async ({ page }) => {
  const connections = recordConnections(page);
  await openCreateForm(page);
  // The map list comes from the server, so the lobby has loaded and reached it
  await expect(page.getByLabel('Select Map').locator('option').first()).toBeAttached();
  expect(connections).toHaveLength(0);

  await startGame(page, 'Alice');
  await expectPlayers(page, ['Alice']);
  expect(connections).toHaveLength(1);
  expect(connections[0].url.pathname).toBe('/ws');
  expect(connections[0].url.searchParams.get('roomId')).toBe(roomIdOf(page));
});

test('exiting a game closes its connection, and a second game can be played', async ({ page }) => {
  const connections = recordConnections(page);
  await createGame(page, 'Alice');
  await page.getByRole('button', { name: 'Exit Game' }).click();
  await expect(page).toHaveURL('/');
  await expect.poll(() => connections[0].closed).toBe(true);
  expect(connections[0].sent.at(-1)).toBe('ExitGame');

  await clickCreateNewGame(page);
  await startGame(page, 'Alice again');
  await expectPlayers(page, ['Alice again']);
  await expectPlayerMoves(page, 'Alice again');
  expect(connections).toHaveLength(2);
  expect(connections[1].url.searchParams.get('roomId')).toBe(roomIdOf(page));
});

test("a new game after the browser's Back button can be played, and takes the player out of the old room", async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage);
  await alice.goBack();
  await expect(alice).toHaveURL('/');

  await clickCreateNewGame(alice);
  await startGame(alice, 'Alice again');
  await expectPlayers(alice, ['Alice again']);
  await expectPlayerMoves(alice, 'Alice again');
  await expectPlayers(bob, ['Bob']);
});

test('a connection that is cut comes back, and the player plays on', async ({ page }) => {
  const connections = [];
  await page.routeWebSocket(/\/ws\?/, (client) => {
    connections.push({ client, server: client.connectToServer() });
  });
  await createGame(page, 'Alice');
  await expectPlayers(page, ['Alice']);
  const connecting = page.getByText('Connecting to server...');
  await expect(connecting).toBeHidden();
  expect(connections).toHaveLength(1);

  const [{ client, server }] = connections;
  await Promise.all([client.close({ code: 4000 }), server.close()]);
  await expect(connecting).toBeVisible();
  await expect(connecting).toBeHidden({ timeout: 5_000 });
  await expect(page.locator('.error-message')).toBeHidden();
  expect(connections).toHaveLength(2);
  await expectPlayerMoves(page, 'Alice');
});

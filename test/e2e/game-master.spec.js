import { expect, startTwoPlayerGame, test } from './game.js';

// The server passes the role on 30 s after the game master lost its connection, and looks once a
// second
const LOST_CONNECTION_MS = 40_000;

test('both players see that the creator is the game master, and the other player is once it exits', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage);
  await expect(alice.getByText('Game master: you')).toBeVisible();
  await expect(bob.getByText('Game master: Alice')).toBeVisible();

  await alice.getByRole('button', { name: 'Exit Game' }).click();
  await expect(bob.getByText('Game master: you')).toBeVisible({ timeout: 2_000 });
});

test('the other player is the game master once the creator has closed its page for 30 s', async ({ newPlayerPage }) => {
  test.setTimeout(LOST_CONNECTION_MS + 30_000);
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage);
  await expect(bob.getByText('Game master: Alice')).toBeVisible();

  // A closed page sends no exit, so Alice stays in the room without a connection
  await alice.context().close();
  await expect(bob.getByText('Game master: you')).toBeVisible({ timeout: LOST_CONNECTION_MS });
});

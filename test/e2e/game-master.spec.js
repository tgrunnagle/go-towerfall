import {
  advancedOptions, closeAdvancedOptions, createGame, expect, expectOnGround, expectPlaying, expectShown, heldRoom, openRoomSettings, shoot,
  startOneRoundMatch, startTwoPlayerGame, test,
} from './game.js';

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

test('in free play the game master turns spikes off, and the other player sees them off and cannot save', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { firstTo: 'Free play (no rounds)' });
  await expect(alice.getByText('Game master: you')).toBeVisible();
  await openRoomSettings(alice);
  await advancedOptions(alice).getByLabel('Spikes', { exact: true }).uncheck();
  await advancedOptions(alice).getByRole('button', { name: 'Save' }).click();
  await expect.poll(async () => (await heldRoom(bob)).settings?.disabledFeatures).toEqual(['spikes']);

  await openRoomSettings(bob);
  // The window sits in the room's info, whose shadow for the wall would smear its text
  await expect(advancedOptions(bob).getByText('Only the game master can change the settings')).toHaveCSS('text-shadow', 'none');
  const spikes = advancedOptions(bob).getByLabel('Spikes', { exact: true });
  await expect(spikes).not.toBeChecked();
  await expect(spikes).toBeDisabled();
  await expect(advancedOptions(bob).getByText('Only the game master can change the settings')).toBeVisible();
  await expect(advancedOptions(bob).getByRole('button', { name: 'Save' })).toHaveCount(0);
});

test('a player that is not the game master sees the settings read only, and O on the awards screen does nothing for it', async ({ newPlayerPage }) => {
  const { alice, bob } = await startOneRoundMatch(newPlayerPage);
  await openRoomSettings(bob);
  await expect(advancedOptions(bob).getByLabel('First to')).toHaveValue('1');
  await expect(advancedOptions(bob).getByLabel('First to')).toBeDisabled();
  await expect(advancedOptions(bob).getByLabel('Spikes', { exact: true })).toBeDisabled();
  await expect(advancedOptions(bob).getByRole('button', { name: 'Save' })).toHaveCount(0);
  await closeAdvancedOptions(bob);

  await expectPlaying(alice);
  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  await expectShown([bob], 'Alice wins the match');
  // The game handles a key press before press() returns, so a pause would have been asked for by then
  const pauseRequests = [];
  bob.on('request', (request) => { if (/\/(pause|resume)$/.test(new URL(request.url()).pathname)) pauseRequests.push(request.url()); });
  await bob.evaluate(() => {
    const { options } = window.gameInstance;
    const passOn = options.onPauseKey;
    window.pauseKeys = [];
    options.onPauseKey = (action) => {
      window.pauseKeys.push(action);
      passOn?.(action);
    };
  });
  await bob.keyboard.press('o');
  expect(await bob.evaluate(() => window.pauseKeys)).toEqual([]);
  expect(pauseRequests).toEqual([]);
  await expect(advancedOptions(bob)).toHaveCount(0);
  // The same key pauses for the game master
  await alice.keyboard.press('o');
  await expect(advancedOptions(alice)).toBeVisible();
  await expect.poll(async () => (await heldRoom(bob)).phase).toBe('paused');
});

test('a save the server refuses shows its error, and the window keeps the change', async ({ page }) => {
  await createGame(page, 'Alice', { firstTo: 'Free play (no rounds)' });
  await page.route('**/api/rooms/*/settings', (route) => route.fulfill({
    status: 409, contentType: 'application/json', body: JSON.stringify({ success: false, error: 'Settings change between rounds' }),
  }));
  await openRoomSettings(page);
  const spikes = advancedOptions(page).getByLabel('Spikes', { exact: true });
  await spikes.uncheck();
  await advancedOptions(page).getByRole('button', { name: 'Save' }).click();
  await expect(advancedOptions(page).getByText('Settings change between rounds')).toBeVisible();
  await expect(spikes).not.toBeChecked();
  expect((await heldRoom(page)).settings.disabledFeatures).toBeUndefined();
});

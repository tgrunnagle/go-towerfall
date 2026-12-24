import {
  advancedOptions, applyAdvancedOptions, cancelAdvancedOptions, closeAdvancedOptions, createGame, expect, expectInGame,
  expectOnGround, expectPlayerMoves, expectPlaying, expectShown, fillJoinForm, heldArrowsAndItems, heldMap, heldPlayers, heldRoom,
  OPEN_MAP_TYPE, openRoomSettings, shoot, startOneRoundMatch, startTwoPlayerGame, submitJoinForm, test,
} from './game.js';

// Records the changes of settings that page sends from now on
const recordSettingsRequests = (page) => {
  const requests = [];
  page.on('request', (request) => {
    if (request.method() === 'PUT' && new URL(request.url()).pathname.endsWith('/settings')) requests.push(request.postDataJSON());
  });
  return requests;
};

// The heading of the game page, with the room's name
const roomHeading = (page, name) => page.getByRole('heading', { name: `Game Room: ${name}` });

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

test('in free play Cancel sends nothing, and OK sends one change that the other player sees, read only with Close', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { firstTo: 'Free play (no rounds)' });
  await expect(alice.getByText('Game master: you')).toBeVisible();
  const requests = recordSettingsRequests(alice);
  const spikes = advancedOptions(alice).getByLabel('Spikes', { exact: true });

  // Cancel, by the button and by Escape, drops the change
  await openRoomSettings(alice);
  await spikes.uncheck();
  await cancelAdvancedOptions(alice);
  await openRoomSettings(alice);
  await expect(spikes).toBeChecked();
  await spikes.uncheck();
  await alice.keyboard.press('Escape');
  await expect(advancedOptions(alice)).toHaveCount(0);
  // OK with nothing changed closes the window too
  await openRoomSettings(alice);
  await expect(spikes).toBeChecked();
  await advancedOptions(alice).getByRole('button', { name: 'OK', exact: true }).click();
  await expect(advancedOptions(alice)).toHaveCount(0);
  // Long enough for a request that should not come
  await alice.waitForTimeout(500);
  expect(requests).toEqual([]);
  expect((await heldRoom(bob)).settings.disabledFeatures).toBeUndefined();

  await openRoomSettings(alice);
  await spikes.uncheck();
  await advancedOptions(alice).getByRole('button', { name: 'OK', exact: true }).click();
  await expect(advancedOptions(alice)).toHaveCount(0);
  await expect.poll(async () => (await heldRoom(bob)).settings?.disabledFeatures).toEqual(['spikes']);
  expect(requests).toHaveLength(1);
  expect(requests[0]).toMatchObject({ roomName: 'Browser test', disabledFeatures: ['spikes'] });

  await openRoomSettings(bob);
  // The window sits in the room's info, whose shadow for the wall would smear its text
  await expect(advancedOptions(bob).getByText('Only the game master can change the settings')).toHaveCSS('text-shadow', 'none');
  const bobSpikes = advancedOptions(bob).getByLabel('Spikes', { exact: true });
  await expect(bobSpikes).not.toBeChecked();
  await expect(bobSpikes).toBeDisabled();
  await expect(advancedOptions(bob).getByLabel('Room Name')).toBeDisabled();
  await expect(advancedOptions(bob).getByRole('button')).toHaveText(['Close']);
  await closeAdvancedOptions(bob);
});

test('a player that is not the game master sees the settings read only, and O on the awards screen does nothing for it', async ({ newPlayerPage }) => {
  const { alice, bob } = await startOneRoundMatch(newPlayerPage);
  await openRoomSettings(bob);
  await expect(advancedOptions(bob).getByLabel('First to')).toHaveValue('1');
  await expect(advancedOptions(bob).getByLabel('First to')).toBeDisabled();
  await expect(advancedOptions(bob).getByLabel('Spikes', { exact: true })).toBeDisabled();
  await expect(advancedOptions(bob).getByRole('button')).toHaveText(['Close']);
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

  // O again, from a checkbox of the window with a change not sent, drops the change and resumes
  const requests = recordSettingsRequests(alice);
  await advancedOptions(alice).getByLabel('Spikes', { exact: true }).uncheck();
  await alice.keyboard.press('o');
  await expect(advancedOptions(alice)).toHaveCount(0);
  await expect.poll(async () => (await heldRoom(bob)).phase).not.toBe('paused');
  expect(requests).toEqual([]);
  expect((await heldRoom(bob)).settings.disabledFeatures).toBeUndefined();
});

test('an OK the server refuses keeps the window open with its error and the draft', async ({ page }) => {
  await createGame(page, 'Alice', { firstTo: 'Free play (no rounds)' });
  // The role may pass on while the window is open
  await page.route('**/api/rooms/*/settings', (route) => route.fulfill({
    status: 403, contentType: 'application/json', body: JSON.stringify({ success: false, error: 'Only the game master can do that' }),
  }));
  await openRoomSettings(page);
  const spikes = advancedOptions(page).getByLabel('Spikes', { exact: true });
  await spikes.uncheck();
  await advancedOptions(page).getByLabel('Room Name').fill('Refused name');
  await advancedOptions(page).getByRole('button', { name: 'OK', exact: true }).click();
  await expect(advancedOptions(page).getByText('Only the game master can do that')).toBeVisible();
  await expect(advancedOptions(page)).toBeVisible();
  await expect(spikes).not.toBeChecked();
  await expect(advancedOptions(page).getByLabel('Room Name')).toHaveValue('Refused name');
  const held = (await heldRoom(page)).settings;
  expect(held.disabledFeatures).toBeUndefined();
  expect(held.roomName).toBe('Browser test');
});

test('the game master renames the room during a round, both headings change at once, and a player that joins later gets the new name', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { firstTo: '3 rounds', items: 'No items' });
  for (const page of [alice, bob]) await expect(roomHeading(page, 'Browser test')).toBeVisible();
  await expectPlaying(alice);

  await openRoomSettings(alice);
  // During a round the name changes at once, and the rest waits for the next round
  await expect(advancedOptions(alice).getByText('A change applies next round; the room name changes at once')).toBeVisible();
  await expect(advancedOptions(alice).getByLabel('Spikes', { exact: true })).toBeEnabled();
  const name = advancedOptions(alice).getByLabel('Room Name');
  await expect(name).toHaveValue('Browser test');
  // Typed into the field, the keys of the game move nobody, and a space is typed
  await name.fill('');
  await expect(advancedOptions(alice).getByText('The room needs a name')).toBeVisible();
  await expect(advancedOptions(alice).getByRole('button', { name: 'OK', exact: true })).toBeDisabled();
  await alice.evaluate(() => {
    const game = window.gameInstance;
    const send = game.sendMessage.bind(game);
    window.sentKeys = [];
    game.sendMessage = (type, payload) => {
      if (type === 'Key') window.sentKeys.push(payload.key);
      return send(type, payload);
    };
  });
  await name.pressSequentially('Dawn wars');
  await expect(name).toHaveValue('Dawn wars');
  expect(await alice.evaluate(() => window.sentKeys)).toEqual([]);
  const requests = recordSettingsRequests(alice);
  await advancedOptions(alice).getByRole('button', { name: 'OK', exact: true }).click();
  await expect(advancedOptions(alice)).toHaveCount(0);
  expect(requests).toHaveLength(1);
  expect(requests[0].roomName).toBe('Dawn wars');
  for (const page of [alice, bob]) await expect(roomHeading(page, 'Dawn wars')).toBeVisible();
  expect((await heldRoom(bob)).phase).toMatch(/^(countdown|playing)$/);
  // A rename alone leaves nothing waiting
  for (const page of [alice, bob]) await expect(page.getByText('Settings change next round')).toHaveCount(0);

  const carol = await newPlayerPage();
  const code = await alice.locator('p', { hasText: 'Room Code:' }).locator('strong').innerText();
  const password = await alice.locator('p', { hasText: 'Password:' }).locator('strong').innerText();
  await fillJoinForm(carol, 'Carol', { code, password });
  await submitJoinForm(carol);
  await expectInGame(carol, 'Carol');
  await expect(roomHeading(carol, 'Dawn wars')).toBeVisible();
});

test('in free play the game master changes the map, and both see it at once, with everyone alive and nothing from the old map', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: 'Free play (no rounds)', items: 'No items' });
  const pages = [alice, bob];
  const first = await heldMap(alice);
  // Bob can spawn above Alice and kill her by landing on her. He walks out from under the spawn
  // point, or she could respawn above him and kill him in the same way, and so on
  await expectPlayerMoves(bob, 'Bob');
  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  // Bob respawns 5 s after his death in free play
  await expect.poll(async () => (await heldPlayers(alice)).find(player => player.name === 'Bob').dead).toBe(true);

  await openRoomSettings(alice);
  const map = advancedOptions(alice).getByLabel('Map', { exact: true });
  await expect(map).toHaveValue('');
  await expect(map.locator('option:checked')).toHaveText('Keep current map');
  await map.selectOption('keep');
  await applyAdvancedOptions(alice);

  for (const page of pages) {
    await expect.poll(async () => (await heldMap(page)).blocks, { timeout: 2_000 }).not.toEqual(first.blocks);
    await expect.poll(async () => (await heldPlayers(page)).map(({ name, dead }) => ({ name, dead })), { timeout: 2_000 })
      .toEqual([{ name: 'Alice', dead: false }, { name: 'Bob', dead: false }]);
    expect(await heldArrowsAndItems(page)).toBe(0);
    // The map is no setting
    expect((await heldRoom(page)).settings.mapType).toBeUndefined();
  }
  await expect.poll(() => heldMap(bob)).toEqual(await heldMap(alice));
  // The window keeps the current map again
  await openRoomSettings(alice);
  await expect(map).toHaveValue('');
  await cancelAdvancedOptions(alice);
});

import {
  addBotWithButton, createGame, dashCooldownOf, expect, expectInGame, expectListed, expectOnGround, expectPlayerMoves, expectPlayers,
  expectPlaying, expectShown, expectWalk, fillJoinForm, heldPlayers, joinAsSpectator, OPEN_MAP_TYPE, removeBotWithButton, shoot,
  shownTexts, startOneRoundMatch, startTwoPlayerGame, submitJoinForm, test,
} from './game.js';

const FREE_PLAY = { mapType: OPEN_MAP_TYPE, firstTo: 'Free play (no rounds)' };

const spectateButton = (page) => page.getByRole('button', { name: 'Spectate', exact: true });
const playButton = (page) => page.getByRole('button', { name: 'Play', exact: true });
const controlsList = (page) => page.locator('details.instructions');

// The page is that of a spectator, or of a player
async function expectSpectating(page) {
  await expect(page.getByText('You are spectating')).toBeVisible();
  await expect(playButton(page)).toBeVisible();
  await expect(spectateButton(page)).toHaveCount(0);
  await expect(controlsList(page)).toHaveCount(0);
}

async function expectPlayerPage(page) {
  await expect(controlsList(page)).toBeVisible();
  await expect(spectateButton(page)).toBeVisible();
  await expect(playButton(page)).toHaveCount(0);
  await expect(page.getByText('You are spectating')).toHaveCount(0);
}

async function spectate(page) {
  await spectateButton(page).click();
  await expectSpectating(page);
}

async function play(page) {
  await playButton(page).click();
  await expectPlayerPage(page);
}

const heldPlayer = async (page, name) => (await heldPlayers(page)).find(player => player.name === name);

const heldRound = (page) => page.evaluate(() => window.gameInstance.gameStateManager.match?.round);

test('a player clicks Spectate in free play: both pages lose the player and name the spectator, and the other plays on', async ({ newPlayerPage }) => {
  // AC1.1 and AC2.2 of #498
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, FREE_PLAY);
  await spectate(alice);
  for (const page of [alice, bob]) await expectPlayers(page, ['Bob']);
  await expectShown([alice, bob], 'Spectators:', 'Alice');
  await expect(bob.getByText('Game master: Alice')).toBeVisible();
  await expect(alice.getByText('Game master: you')).toBeVisible();
  for (const watcher of [bob, alice]) await expectPlayerMoves(bob, 'Bob', watcher);
});

test('the Spectate and Play buttons are drawn as pixel art, like the Mute button beside them', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', FREE_PLAY);
  const look = (button) => button.evaluate((element) => {
    const { borderImageSource, borderImageSlice, borderTopWidth, imageRendering, backgroundColor, fontFamily, fontSize, color, height, filter } =
      getComputedStyle(element);
    return { borderImageSource, borderImageSlice, borderTopWidth, imageRendering, backgroundColor, fontFamily, fontSize, color, height, filter };
  });
  const muteButton = alice.getByRole('button', { name: 'Mute (M)' });
  const mute = await look(muteButton);
  expect(mute).toMatchObject({ borderImageSlice: '5 fill', imageRendering: 'pixelated' });
  await muteButton.hover();
  const hoveredMute = await look(muteButton);
  expect(hoveredMute.filter).not.toBe(mute.filter);

  for (const [button, click] of [[spectateButton(alice), spectate], [playButton(alice), play]]) {
    await alice.mouse.move(0, 0);
    expect(await look(button)).toEqual(mute);
    await button.hover();
    expect(await look(button)).toEqual(hoveredMute);
    await click(alice);
  }
});

test('a player who clicks Spectate during a round of two leaves the match to the other', async ({ newPlayerPage }) => {
  // AC1.2 of #498
  const { alice, bob } = await startOneRoundMatch(newPlayerPage);
  await expectPlaying(alice);
  await spectateButton(alice).click();
  await expectShown([alice, bob], 'Bob wins the match');
  await expectSpectating(alice);
});

test('a reload keeps the role of a player who switched to spectator', async ({ newPlayerPage }) => {
  // AC1.4 of #498
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, FREE_PLAY);
  const roomCode = alice.locator('p', { hasText: 'Room Code:' }).locator('strong');
  const code = await roomCode.innerText();
  await spectate(alice);
  await expectPlayers(bob, ['Bob']);

  await alice.reload();
  await expectInGame(alice, 'Alice');
  await expect(roomCode).toHaveText(code);
  await expectPlayers(alice, ['Bob']);
  await expectSpectating(alice);
  await expectShown([alice, bob], 'Spectators:', 'Alice');
  await expectPlayers(bob, ['Bob']);
});

test('the game master watches a match of bots, stays the game master, and adds and removes bots', async ({ newPlayerPage }) => {
  // AC2.1 of #498. Bots may need the whole 60 s of a round
  test.setTimeout(180_000);
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE, firstTo: '10 rounds' });
  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bot 1 (M)']);
  await addBotWithButton(alice, 'Bot 2 (M)', ['Alice', 'Bot 1 (M)', 'Bot 2 (M)']);
  await expectPlaying(alice);
  await spectate(alice);
  await expectPlayers(alice, ['Bot 1 (M)', 'Bot 2 (M)']);
  await expect(alice.getByText('Game master: you')).toBeVisible();

  const round = await heldRound(alice);
  await expectWalk(alice, ['Bot 1 (M)', 'Bot 2 (M)']);
  await expect.poll(() => heldRound(alice), { timeout: 90_000 }).toBeGreaterThan(round);

  await addBotWithButton(alice, 'Bot 3 (M)', ['Bot 1 (M)', 'Bot 2 (M)', 'Bot 3 (M)']);
  await removeBotWithButton(alice, 'Bot 1 (M)');
  await expectListed(alice, ['Bot 2 (M)', 'Bot 3 (M)']);
  await expectPlayers(alice, ['Bot 2 (M)', 'Bot 3 (M)']);
  await expect(alice.getByText('Game master: you')).toBeVisible();
  await expectSpectating(alice);
});

test('a spectator clicks Play in free play, respawns after 5 s and moves on both pages', async ({ newPlayerPage }) => {
  // AC3.1 of #498
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, FREE_PLAY);
  await spectate(alice);
  await expectPlayers(bob, ['Bob']);
  await expectShown([alice, bob], 'Spectators:', 'Alice');

  const clickedAt = Date.now();
  await play(alice);
  for (const page of [alice, bob]) {
    await expectPlayers(page, ['Alice', 'Bob']);
    expect(await heldPlayer(page, 'Alice')).toMatchObject({ dead: true });
    await expect.poll(() => shownTexts(page)).not.toContain('Spectators:');
  }
  await expect.poll(async () => (await heldPlayer(alice, 'Alice')).dead, { intervals: [100] }).toBe(false);
  // The server respawns it 5 s after the switch by its own clock, which in Docker's VM can run some
  // percent faster than this one. TestSetSpectator_BackToPlayer checks the exact time
  expect(Date.now() - clickedAt).toBeGreaterThan(4_000);
  for (const watcher of [alice, bob]) await expectPlayerMoves(alice, 'Alice', watcher);
});

test('who joined as a spectator clicks Play during a match and plays from the next round on', async ({ newPlayerPage }) => {
  // AC3.2 of #498
  test.setTimeout(60_000);
  const alice = await newPlayerPage();
  const room = await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', items: 'No items' });
  const carol = await joinAsSpectator(newPlayerPage, 'Carol', room);
  const bob = await newPlayerPage();
  await fillJoinForm(bob, 'Bob', room);
  await submitJoinForm(bob);
  await expectPlaying(alice);
  await expectOnGround(alice);

  await play(carol);
  for (const page of [alice, carol]) {
    await expectPlayers(page, ['Alice', 'Bob', 'Carol']);
    expect(await heldPlayer(page, 'Carol')).toMatchObject({ dead: true });
  }
  expect(await heldRound(carol)).toBe(1);

  await shoot(alice, 'Alice', 'Bob');
  await expect.poll(() => heldRound(carol)).toBe(2);
  await expect.poll(async () => (await heldPlayer(alice, 'Carol')).dead).toBe(false);
  await expectPlaying(carol);
  for (const watcher of [carol, alice]) await expectPlayerMoves(carol, 'Carol', watcher);
});

test('the page of each role, and after a click on Play, Space dashes and does not switch back', async ({ newPlayerPage }) => {
  // AC4.1 of #498
  const alice = await newPlayerPage();
  let switches = 0;
  alice.on('websocket', socket => socket.on('framesent', ({ payload }) => {
    if (String(payload).includes('"SetSpectator"')) switches++;
  }));
  await createGame(alice, 'Alice', FREE_PLAY);
  await expectPlayerPage(alice);
  await spectate(alice);
  await play(alice);
  expect(switches).toBe(2);

  await expect.poll(async () => (await heldPlayer(alice, 'Alice'))?.dead).toBe(false);
  const before = await dashCooldownOf(alice, 'Alice');
  await alice.keyboard.press('Space');
  await expect.poll(() => dashCooldownOf(alice, 'Alice')).toBeGreaterThan(before);
  // The dash came from the server after the key was released, so a pressed button would have sent by now
  expect(switches).toBe(2);
  await expectPlayerPage(alice);
  await expectPlayers(alice, ['Alice']);
});

test('a training room offers a spectator neither button', async ({ newPlayerPage }) => {
  // AC4.4 of #498
  const page = await newPlayerPage();
  await page.goto('/');
  const api = await page.evaluate(() => window.APP_CONFIG.BACKEND_API_URL);
  const response = await page.request.post(`${api}/api/createGame`, {
    data: { playerName: 'Trainee', roomName: 'Training', mapType: OPEN_MAP_TYPE, trainingMode: true },
  });
  const { roomCode, roomPassword } = await response.json();
  const carol = await joinAsSpectator(newPlayerPage, 'Carol', { code: roomCode, password: roomPassword });
  // The full update that names the players says too that Carol spectates
  await expectPlayers(carol, ['Trainee']);
  await expect(carol.getByRole('button', { name: 'Exit Game' })).toBeVisible();
  await expect(spectateButton(carol)).toHaveCount(0);
  await expect(playButton(carol)).toHaveCount(0);
  await expect(carol.getByText('You are spectating')).toBeVisible();
});

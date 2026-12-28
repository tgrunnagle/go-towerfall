import {
  addBotWithButton, advancedOptions, applyAdvancedOptions, botsTeamsButton, botsTeamsWindow, closeBotsTeams, createGame, expect, expectBotsTeamsNamed, expectInGame, expectOnGround, expectPlayerMoves, expectPlayers,
  expectPlaying, expectShown, fillCreateForm, fillJoinForm, heldRoom, inBotsTeams, OPEN_MAP_GROUND_Y, OPEN_MAP_TYPE, openBotsTeams, openCreateForm, openRoomSettings, shoot,
  shownTexts, startedRequest, startOneRoundMatch, startTwoPlayerGame, submitJoinForm, test,
} from './game.js';

// How far apart a shooter and its target stand at least, so that the arrow flies to it
const SHOT_DISTANCE_PX = 200;

test('the create form offers teams, everyone for themselves at first and disabled in free play', async ({ page }) => {
  await openCreateForm(page);
  const teams = page.getByLabel('Teams');
  await expect(teams.getByRole('option')).toHaveText(['Everyone for themselves', 'Two teams']);
  await expect(teams).toHaveValue('solo');
  await expect(teams).toBeEnabled();

  await teams.selectOption('Two teams');
  await page.getByLabel('First to').selectOption('Free play (no rounds)');
  await expect(teams).toHaveValue('solo');
  await expect(teams).toBeDisabled();

  // The choice comes back with the rounds
  await page.getByLabel('First to').selectOption('3 rounds');
  await expect(teams).toHaveValue('teams');
});

for (const { name, options, want } of [
  { name: 'two teams', options: { teams: 'Two teams' }, want: { teams: true, roundsToWin: 5 } },
  { name: 'everyone for themselves', options: {}, want: { teams: false, roundsToWin: 5 } },
  { name: 'in free play', options: { teams: 'Two teams', firstTo: 'Free play (no rounds)' }, want: { teams: false, roundsToWin: 0 } },
]) {
  test(`the create form sends teams: ${name}`, async ({ page }) => {
    await openCreateForm(page);
    await fillCreateForm(page, 'Alice', options);
    expect(await startedRequest(page)).toMatchObject(want);
  });
}

// The players the game client in this page holds, with their teams and colours, by name
const heldTeamPlayers = (page) => page.evaluate(() => Object.fromEntries(
  Object.values(window.gameInstance.gameStateManager.gameObjects)
    .filter(object => object.serverState.objectType === 'player')
    .map(object => {
      const { name, x, y, dead, team } = object.serverState;
      return [name, { x, y, dead, team, color: object.getPlayerColor() }];
    })));

// Makes the players of team 1 shoot the living players of team 2 until none is left. A shooter
// stands far enough from its target, and walks away from it first if nobody does, to the side of it
// on which the floor is longer: the one with the shortest walk, which lets go of the key well before
// the edge of the floor
async function killTeam2(pages) {
  const names = Object.keys(pages);
  const watcher = pages[names[0]];
  for (let shot = 0; shot < 8; shot++) {
    const held = await heldTeamPlayers(watcher);
    const targets = names.filter(name => held[name].team === 2 && !held[name].dead);
    if (targets.length === 0) return;
    const shooters = names.filter(name => held[name].team === 1 && !held[name].dead);
    const target = targets[0];
    const distance = (name) => Math.abs(held[name].x - held[target].x);
    let shooter = shooters.find(name => distance(name) >= SHOT_DISTANCE_PX);
    if (!shooter) {
      const direction = held[target].x < 400 ? 1 : -1;
      const key = direction === 1 ? 'd' : 'a';
      [shooter] = shooters.sort((a, b) => (held[b].x - held[a].x) * direction);
      await pages[shooter].keyboard.down(key);
      await expect.poll(async () => ((await heldTeamPlayers(watcher))[shooter].x - held[target].x) * direction, { intervals: [20] })
        .toBeGreaterThan(SHOT_DISTANCE_PX);
      await pages[shooter].keyboard.up(key);
    }
    await expect.poll(async () => {
      const now = await heldTeamPlayers(watcher);
      return [shooter, target].map(name => Math.round(now[name].y));
    }).toEqual([OPEN_MAP_GROUND_Y, OPEN_MAP_GROUND_Y]);
    await shoot(pages[shooter], shooter, target);
    // Until it lands, or flies on through a teammate of the shooter: a miss is shot again
    await waitForDeath(watcher, target, 3000);
  }
  throw new Error(`team 2 still lives after 8 shots: ${JSON.stringify(await heldTeamPlayers(watcher))}`);
}

// Waits up to timeoutMs for the player named target to die, as watcher sees it, and reports
// whether it did
async function waitForDeath(watcher, target, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if ((await heldTeamPlayers(watcher))[target].dead) return true;
    await watcher.waitForTimeout(100);
  }
  return false;
}

test('four players play a round two against two, and all see the teams and which won', async ({ newPlayerPage }) => {
  // Round 1, which the two who join during it wait out, then round 2
  test.setTimeout(90_000);
  const alice = await newPlayerPage();
  // Without items, so that nobody gets a shield
  const room = await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', teams: 'Two teams', items: 'No items' });
  const pages = { Alice: alice };
  for (const name of ['Bob', 'Carol', 'Dave']) {
    const page = await newPlayerPage();
    await fillJoinForm(page, name, room);
    await submitJoinForm(page);
    await expectInGame(page, name);
    pages[name] = page;
  }
  const all = Object.values(pages);

  // Those who join one after the other are two against two, in the colours of their teams
  await expect.poll(async () => Object.entries(await heldTeamPlayers(alice)).map(([name, { team }]) => [name, team]).sort())
    .toEqual([['Alice', 1], ['Bob', 2], ['Carol', 1], ['Dave', 2]]);
  for (const page of all) {
    await expect.poll(async () => Object.keys(await heldTeamPlayers(page)).length).toBe(4);
    const held = await heldTeamPlayers(page);
    expect(held.Carol.color).toBe(held.Alice.color);
    expect(held.Dave.color).toBe(held.Bob.color);
    expect(held.Alice.color).not.toBe(held.Bob.color);
  }
  await expectShown(all, 'Alice, Carol  0', 'Bob, Dave  0');

  // Round 1 started as Bob joined, so Carol and Dave wait for round 2
  await expectPlaying(alice);
  await killTeam2(pages);
  await expectShown(all, 'Orange wins the round', 'Alice, Carol  1', 'Bob, Dave  0');

  // Round 2, with all four
  await expect.poll(async () => Object.values(await heldTeamPlayers(alice)).filter(({ dead }) => !dead).length, { timeout: 10_000 })
    .toBe(4);
  await expectPlaying(alice);
  await killTeam2(pages);
  await expectShown(all, 'Orange wins the round', 'Alice, Carol  2', 'Bob, Dave  0');
});

test('a player switches teams with T outside the rounds, and the last of a team cannot while one is played', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  const room = await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', teams: 'Two teams', items: 'No items' });
  const teamOf = async (page, name) => (await heldTeamPlayers(page))[name]?.team;

  // Alone and waiting, Alice may switch, and the hint says how
  await expect.poll(() => teamOf(alice, 'Alice')).toBe(1);
  await expectShown([alice], 'Press T or View to switch teams');
  await alice.keyboard.press('t');
  await expect.poll(() => teamOf(alice, 'Alice')).toBe(2);

  // Bob joins the smaller team, and the match starts
  const bob = await newPlayerPage();
  await fillJoinForm(bob, 'Bob', room);
  await submitJoinForm(bob);
  await expectInGame(bob, 'Bob');
  await expect.poll(() => teamOf(alice, 'Bob')).toBe(1);

  // Once the match is on, the last player of a team cannot switch, and there is no hint
  await expectPlaying(alice);
  await alice.keyboard.press('t');
  await alice.waitForTimeout(500);
  expect(await teamOf(alice, 'Alice')).toBe(2);
  const texts = await shownTexts(alice);
  expect(texts.filter(text => /^Press T|next round$/.test(text))).toEqual([]);
});

// The "Teams" section of the window of bots and teams, and the names it lists under a team
const teamsSection = (page) => page.getByRole('region', { name: 'Teams' });
const listedOn = (page, team) => teamsSection(page).getByRole('list', { name: team }).getByRole('listitem').locator('strong');
// The button of the window while it has teams
const teamsButton = (page) => page.getByRole('button', { name: /^(Teams|Bots and teams)$/, includeHidden: true });
const switchButton = (page, name) => page.getByRole('button', { name: `Switch team of ${name}` });

async function expectTeams(pages, orange, blue) {
  for (const page of pages) {
    await inBotsTeams(page, async () => {
      await expect(listedOn(page, 'Orange')).toHaveText(orange);
      await expect(listedOn(page, 'Blue')).toHaveText(blue);
    });
  }
}

test('at the end of a match the game master pauses, adds a bot and moves it to the other team, and both see it', async ({ newPlayerPage }) => {
  test.setTimeout(60_000);
  const { alice, bob } = await startOneRoundMatch(newPlayerPage, { teams: 'Two teams' });
  const pages = [alice, bob];
  await expectTeams(pages, ['Alice'], ['Bob']);
  // Bob sees the teams, and moves nobody
  await inBotsTeams(alice, () => expect(switchButton(alice, 'Bob')).toBeVisible());
  // The window is named after what it has: only the game master sees the bots while there are none
  await expectBotsTeamsNamed(alice, 'Bots and teams');
  await expectBotsTeamsNamed(bob, 'Teams');
  await openBotsTeams(bob);
  await expect(bob.getByRole('button', { name: /^Switch team/ })).toHaveCount(0);
  await closeBotsTeams(bob);

  await expectPlaying(alice);
  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  await expectShown(pages, 'Orange wins the match');
  await alice.keyboard.press('o');
  await expect(advancedOptions(alice)).toBeVisible();
  await expect.poll(async () => (await heldRoom(bob)).phase).toBe('paused');
  await applyAdvancedOptions(alice);

  // The bot joins the smaller team, or team 1 of two as big
  await addBotWithButton(alice, 'Bot 1 (M)', ['Alice', 'Bob', 'Bot 1 (M)']);
  await expectTeams(pages, ['Alice', 'Bot 1 (M)'], ['Bob']);
  await inBotsTeams(alice, () => switchButton(alice, 'Bot 1 (M)').click());
  await expectTeams(pages, ['Alice'], ['Bob', 'Bot 1 (M)']);
  expect((await heldRoom(alice)).phase).toBe('paused');
  await openBotsTeams(bob);
  await expect(bob.getByRole('button', { name: /^Switch team/ })).toHaveCount(0);
});

test('while a round is played Switch team refuses to empty a team, and the game goes on', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', teams: 'Two teams', items: 'No items' });
  await expectTeams([alice, bob], ['Alice'], ['Bob']);
  await expectPlaying(alice);
  await openBotsTeams(alice);
  await switchButton(alice, 'Bob').click();
  await expect(teamsSection(alice).getByRole('alert')).toHaveText('A team cannot be left empty');
  await expectTeams([alice, bob], ['Alice'], ['Bob']);
  expect((await heldRoom(alice)).phase).toBe('playing');
  // With the window closed the keys play
  await closeBotsTeams(alice);
  await expectPlayerMoves(alice, 'Alice', bob);
});

test('switches with T and by the game master during a round take effect in the next one', async ({ newPlayerPage }) => {
  test.setTimeout(90_000);
  const alice = await newPlayerPage();
  const room = await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', teams: 'Two teams', items: 'No items' });
  const pages = { Alice: alice };
  for (const name of ['Bob', 'Carol', 'Dave']) {
    const page = await newPlayerPage();
    await fillJoinForm(page, name, room);
    await submitJoinForm(page);
    await expectInGame(page, name);
    pages[name] = page;
  }
  const all = Object.values(pages);
  const waits = (page, name) => teamsSection(page).getByRole('listitem').filter({ hasText: name }).getByText('next round');
  await expectTeams(all, ['Alice', 'Carol'], ['Bob', 'Dave']);
  await expectPlaying(alice);

  // Carol, who waits for round 2, is told how, switches, changes her mind, and switches again
  await expectShown([pages.Carol], 'Press T or View to switch teams next round');
  await pages.Carol.keyboard.press('t');
  await expectShown([pages.Carol], 'You join Blue next round', 'Press T or View to stay on your team');
  await pages.Carol.keyboard.press('t');
  await expectShown([pages.Carol], 'Press T or View to switch teams next round');
  await pages.Carol.keyboard.press('t');
  await expectShown([pages.Carol], 'You join Blue next round');

  // The game master moves Bob, who is alive, takes the move back, and moves him again
  await openBotsTeams(alice);
  await expect(waits(alice, 'Carol')).toHaveText('Blue next round');
  await switchButton(alice, 'Bob').click();
  await expect(waits(alice, 'Bob')).toHaveText('Orange next round');
  await switchButton(alice, 'Bob').click();
  await expect(waits(alice, 'Bob')).toHaveCount(0);
  await switchButton(alice, 'Bob').click();
  await expect(waits(alice, 'Bob')).toHaveText('Orange next round');
  await closeBotsTeams(alice);
  await expectShown([pages.Bob], 'You join Orange next round');

  // The round goes on, and is won, with the teams it began with
  await expectTeams(all, ['Alice', 'Carol'], ['Bob', 'Dave']);
  expect((await heldRoom(alice)).phase).toBe('playing');
  await killTeam2(pages);
  await expectShown(all, 'Orange wins the round', 'Alice, Carol  1', 'Bob, Dave  0');

  // Round 2 has the new teams, and nobody waits any more
  await expectShown(all, 'Alice, Bob  1', 'Carol, Dave  0');
  for (const page of all) {
    await expect.poll(async () => Object.entries(await heldTeamPlayers(page)).map(([name, { team }]) => [name, team]).sort())
      .toEqual([['Alice', 1], ['Bob', 1], ['Carol', 2], ['Dave', 2]]);
  }
  await openBotsTeams(alice);
  await expect(teamsSection(alice).getByText('next round')).toHaveCount(0);
  await closeBotsTeams(alice);
  await expectPlaying(alice);
  await killTeam2(pages);
  await expectShown(all, 'Orange wins the round', 'Alice, Bob  2', 'Carol, Dave  0');
});

test('a match room without teams has no Teams section', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds' });
  await expectPlayers(alice, ['Alice', 'Bob']);
  await expect.poll(async () => (await heldRoom(alice)).phase).not.toBeNull();
  await openBotsTeams(alice);
  await expect(botsTeamsWindow(alice).getByRole('heading', { name: 'Teams' })).toHaveCount(0);
  await expect(teamsSection(alice)).toHaveCount(0);
  // Bob has no bots to see either
  await expect(botsTeamsButton(bob)).toHaveCount(0);
});

test('the game master switches teams on and off, and every browser shows the Teams section and the team colours only with teams', async ({ newPlayerPage }) => {
  // A round, so that the change that turns teams off comes in at the next one
  test.setTimeout(90_000);
  const alice = await newPlayerPage();
  // Free play without items, so that nobody gets a shield
  const room = await createGame(alice, 'Alice', { mapType: OPEN_MAP_TYPE, firstTo: 'Free play (no rounds)', items: 'No items' });
  const pages = { Alice: alice };
  for (const name of ['Bob', 'Carol', 'Dave']) {
    const page = await newPlayerPage();
    await fillJoinForm(page, name, room);
    await submitJoinForm(page);
    await expectInGame(page, name);
    pages[name] = page;
  }
  const all = Object.values(pages);
  for (const page of all) {
    await expect.poll(async () => Object.keys(await heldTeamPlayers(page)).length).toBe(4);
    await expect(teamsButton(page)).toHaveCount(0);
  }
  const ownColors = Object.fromEntries(Object.entries(await heldTeamPlayers(alice)).map(([name, { color }]) => [name, color]));

  // Teams is disabled while the draft is free play, and comes with the rounds. One OK makes the
  // room a match of two against two at once
  await openRoomSettings(alice);
  const teams = advancedOptions(alice).getByLabel('Teams');
  await expect(teams).toHaveValue('solo');
  await expect(teams).toBeDisabled();
  await advancedOptions(alice).getByLabel('First to').selectOption('3 rounds');
  await expect(teams).toBeEnabled();
  await teams.selectOption('Two teams');
  await applyAdvancedOptions(alice);

  for (const page of all) {
    await expect.poll(async () => Object.values(await heldTeamPlayers(page)).map(({ team }) => team).sort())
      .toEqual([1, 1, 2, 2]);
    await inBotsTeams(page, async () => {
      await expect(teamsSection(page)).toBeVisible();
      await expect(listedOn(page, 'Orange')).toHaveCount(2);
      await expect(listedOn(page, 'Blue')).toHaveCount(2);
    });
    const held = Object.values(await heldTeamPlayers(page));
    for (const team of [1, 2]) {
      expect(new Set(held.filter(player => player.team === team).map(({ color }) => color)).size).toBe(1);
    }
    expect(held.find(({ team }) => team === 1).color).not.toBe(held.find(({ team }) => team === 2).color);
  }

  // Teams off during the round wait for the next round: the round is still played two against two
  await openRoomSettings(alice);
  await expect(advancedOptions(alice).getByLabel('Teams')).toHaveValue('teams');
  await advancedOptions(alice).getByLabel('Teams').selectOption('Everyone for themselves');
  await applyAdvancedOptions(alice);
  await expect.poll(async () => {
    const { pendingSettings } = await heldRoom(alice);
    return pendingSettings ? Boolean(pendingSettings.teams) : null;
  }).toBe(false);
  expect(Object.values(await heldTeamPlayers(alice)).map(({ team }) => team).sort()).toEqual([1, 1, 2, 2]);
  await expectPlaying(alice);
  await killTeam2(pages);
  await expectShown(all, 'Orange wins the round');

  // The next round is round 1 of a match without teams: no Teams section, and every player in its own colour
  for (const page of all) {
    await expect(teamsButton(page)).toHaveCount(0, { timeout: 10_000 });
    await expect.poll(async () => Object.entries(await heldTeamPlayers(page))
      .map(([name, { team, color }]) => [name, team || 0, color]).sort())
      .toEqual(Object.entries(ownColors).map(([name, color]) => [name, 0, color]).sort());
    await expect.poll(async () => (await heldRoom(page)).settings?.teams ?? false).toBe(false);
  }
});

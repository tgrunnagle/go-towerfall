import {
  createGame, expect, expectInGame, expectPlaying, expectShown, fillCreateForm, fillJoinForm, OPEN_MAP_TYPE, openCreateForm,
  shoot, shownTexts, startedRequest, submitJoinForm, test,
} from './game.js';

// The ground of the open map, where a standing player has its centre
const GROUND_Y = 540;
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
// stands far enough from its target, and walks away from it first if nobody does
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
      [shooter] = shooters;
      const key = held[shooter].x < 400 ? 'd' : 'a';
      await pages[shooter].keyboard.down(key);
      await expect.poll(async () => Math.abs((await heldTeamPlayers(watcher))[shooter].x - held[target].x))
        .toBeGreaterThan(SHOT_DISTANCE_PX + 100);
      await pages[shooter].keyboard.up(key);
    }
    await expect.poll(async () => {
      const now = await heldTeamPlayers(watcher);
      return [shooter, target].map(name => Math.round(now[name].y));
    }).toEqual([GROUND_Y, GROUND_Y]);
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

test('a player switches teams with T outside the rounds, and not while one is played', async ({ newPlayerPage }) => {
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

  // While the round is played nobody switches, and there is no hint
  await expectPlaying(alice);
  await alice.keyboard.press('t');
  await alice.waitForTimeout(500);
  expect(await teamOf(alice, 'Alice')).toBe(2);
  expect(await shownTexts(alice)).not.toContain('Press T or View to switch teams');
});

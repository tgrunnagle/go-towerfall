import {
  advancedOptions, applyAdvancedOptions, cancelAdvancedOptions, closeAdvancedOptions, expect, expectOnGround, expectPlayers,
  expectPlaying, expectShown, fillCreateForm, heldMap, heldPlayers, heldRoom, OPEN_MAP_TYPE, openAdvancedOptions, openCreateForm,
  openRoomSettings, shoot, shownTexts, startedRequest, startOneRoundMatch, startTwoPlayerGame, test,
} from './game.js';

// Records each step of a countdown that the page draws from now on, with the lines of the score
// in the first frame that shows it, as in ['3', 'Alice  0', 'Bob  0']
const recordCountdowns = (page) => page.addInitScript(() => {
  window.countdownSteps = [];
  let frame = [];
  const { fillText } = CanvasRenderingContext2D.prototype;
  CanvasRenderingContext2D.prototype.fillText = function (text, ...args) {
    // The game draws a whole frame before any microtask runs
    if (frame.length === 0) {
      queueMicrotask(() => {
        const step = frame.find(drawn => /^([321]|Go!)$/.test(drawn));
        if (step && window.countdownSteps.at(-1)?.[0] !== step) {
          window.countdownSteps.push([step, ...frame.filter(drawn => /^(Alice|Bob) {2}\d/.test(drawn))]);
        }
        frame = [];
      });
    }
    frame.push(text);
    fillText.call(this, text, ...args);
  };
});

const countdownSteps = (page) => page.evaluate(() => window.countdownSteps);

test('the lobby offers a match to 3, 5 or 10 rounds or free play, and preselects 5', async ({ page }) => {
  await openCreateForm(page);
  const firstTo = page.getByLabel('First to');
  await expect(firstTo).toHaveValue('5');
  await expect(firstTo.getByRole('option')).toHaveText(['3 rounds', '5 rounds', '10 rounds', 'Free play (no rounds)']);
});

for (const { name, options, fill, want } of [
  { name: 'off at first', want: false },
  { name: 'on once ticked', options: { suddenDeath: true }, want: true },
  {
    name: 'off in free play, also if it was ticked before',
    options: { suddenDeath: true },
    fill: async (page, suddenDeath) => {
      await page.getByLabel('First to').selectOption('Free play (no rounds)');
      await openAdvancedOptions(page);
      await expect(suddenDeath).not.toBeChecked();
      await expect(suddenDeath).toBeDisabled();
    },
    want: false,
  },
]) {
  test(`sudden death is ${name}`, async ({ newPlayerPage }) => {
    const page = await newPlayerPage();
    await openCreateForm(page);
    const suddenDeath = page.getByLabel('Sudden death');
    await openAdvancedOptions(page);
    await expect(suddenDeath).not.toBeChecked();
    await expect(suddenDeath).toBeEnabled();
    await expect(suddenDeath).toHaveAccessibleDescription('Lava rises after 40 seconds');
    await applyAdvancedOptions(page);

    await fillCreateForm(page, 'Alice', options);
    await fill?.(page, suddenDeath);
    expect((await startedRequest(page)).suddenDeath).toBe(want);
  });
}

// Whether the canvas has the red of the lava near its bottom, below the ground of the open map
const showsLava = (page) => page.evaluate(() => {
  const { canvas, ctx } = window.gameInstance;
  const [red, green, blue] = ctx.getImageData(canvas.width / 2, canvas.height * 0.995, 1, 1).data;
  return red > 150 && green < 130 && blue < 120;
});

test('two players who stand still see the lava come, and it ends the round', async ({ newPlayerPage }) => {
  test.setTimeout(90_000); // the lava rises after 40 s
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, {
    mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', suddenDeath: true, items: 'No items',
  });
  const pages = [alice, bob];
  const onBoth = (check) => Promise.all(pages.map(check));
  await expectOnGround(alice);
  await onBoth(async page => expect(await showsLava(page)).toBe(false));

  await onBoth(page => expect.poll(() => shownTexts(page), { intervals: [200], timeout: 50_000 }).toContain('Sudden death'));
  await onBoth(page => expect.poll(() => showsLava(page), { intervals: [100] }).toBe(true));
  // Both stand on the ground, so it reaches them at once
  await expectShown(pages, 'Lava', 'Draw', 'Alice  0', 'Bob  0');
});

test('two players play a round, and both see the countdowns and the score', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(async () => {
    const page = await newPlayerPage();
    await recordCountdowns(page);
    return page;
  }, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds' });
  const pages = [alice, bob];
  await expectShown(pages, 'Alice  0', 'Bob  0');
  const countdown = (...score) => ['3', '2', '1', 'Go!'].map(step => [step, ...score]);
  const first = countdown('Alice  0', 'Bob  0');
  await expect.poll(() => countdownSteps(alice)).toEqual(first);
  // It starts as Bob joins, before his page has loaded the game, so how many of its first steps
  // he misses depends on how fast that is
  await expect.poll(async () => (await countdownSteps(bob)).at(-1)).toEqual(first.at(-1));
  const firstOfBob = await countdownSteps(bob);
  expect(firstOfBob).toEqual(first.slice(-firstOfBob.length));

  await expectPlaying(alice);
  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  await expectShown(pages, 'Replay', 'Alice wins the round', 'Alice  1', 'Bob  0');

  for (const page of pages) {
    await expect.poll(async () => (await heldPlayers(page)).map(({ name, dead }) => ({ name, dead })))
      .toEqual([{ name: 'Alice', dead: false }, { name: 'Bob', dead: false }]);
    const texts = await shownTexts(page);
    expect(texts).toEqual(expect.arrayContaining(['Alice  1', 'Bob  0']));
    expect(texts).not.toContain('Alice wins the round');
    expect(texts).not.toContain('Replay');
  }

  const second = countdown('Alice  1', 'Bob  0');
  await expect.poll(() => countdownSteps(alice)).toEqual([...first, ...second]);
  await expect.poll(() => countdownSteps(bob)).toEqual([...firstOfBob, ...second]);
});

test('two players play a match to its end, and both see the winner and the awards', async ({ newPlayerPage }) => {
  // Three rounds, each with its countdown and the 3 s after the winning kill
  test.setTimeout(60_000);
  // Without items, so that Bob, two wins behind, gets no comeback shield in the last round
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', items: 'No items' });
  const pages = [alice, bob];
  for (const round of [1, 2, 3]) {
    await expectPlaying(alice);
    await expectOnGround(alice);
    await shoot(alice, 'Alice', 'Bob');
    if (round < 3) await expectShown(pages, 'Alice wins the round', `Alice  ${round}`);
  }
  // Alice shot once a round, and Bob never
  await expectShown(pages, 'Alice  3', 'Bob  0', 'Alice wins the match', 'Trigger-happy  Alice  3');
});

test('who kills the player who won the last round by a kill takes revenge', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds' });
  const pages = [alice, bob];
  await expectPlaying(alice);
  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  await expectShown(pages, 'Alice wins the round');

  await expectPlaying(bob);
  await expectOnGround(bob);
  await shoot(bob, 'Bob', 'Alice');
  await expectShown(pages, 'Bob wins the round', 'Revenge!');
});

test('a free-play game shows no score', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { firstTo: 'Free play (no rounds)' });
  for (const page of [alice, bob]) {
    await expectPlayers(page, ['Alice', 'Bob']);
    const texts = await shownTexts(page);
    expect(texts).toEqual(expect.arrayContaining(['Alice', 'Bob']));
    expect(texts.filter(text => /^(Alice|Bob) {2}\d|second player|wins|Draw/.test(text))).toEqual([]);
  }
});

// The player in page moves with A or D, whichever its place on the map lets it, seen in watcher
async function expectMovesEitherWay(page, name, watcher) {
  const x = async () => (await heldPlayers(watcher)).find(player => player.name === name).x;
  for (const key of ['d', 'a']) {
    const startX = await x();
    await page.keyboard.down(key);
    try {
      await expect.poll(async () => Math.abs(await x() - startX), { timeout: 3000 }).toBeGreaterThan(10);
      return;
    } catch {
      // A wall on this side; try the other one
    } finally {
      await page.keyboard.up(key);
    }
  }
  throw new Error(`${name} moved neither way`);
}

test('the create form offers a new map every round, ticked at first and off in free play', async ({ page }) => {
  await openCreateForm(page);
  const rotation = page.getByLabel('New map every round');
  const hint = page.getByText('The map of the first round');
  await expect(hint).toBeVisible();
  await openAdvancedOptions(page);
  await expect(rotation).toBeChecked();
  await expect(rotation).toBeEnabled();
  await applyAdvancedOptions(page);

  await page.getByLabel('First to').selectOption('Free play (no rounds)');
  await expect(hint).toBeHidden();
  await openAdvancedOptions(page);
  await expect(rotation).not.toBeChecked();
  await expect(rotation).toBeDisabled();
  await applyAdvancedOptions(page);

  // The choice comes back with the rounds
  await page.getByLabel('First to').selectOption('3 rounds');
  await openAdvancedOptions(page);
  await expect(rotation).toBeChecked();
  await rotation.uncheck();
  await applyAdvancedOptions(page);
  await expect(hint).toBeHidden();
});

// The optional features, by the labels of their checkboxes in the window of advanced options
const FEATURES = ['Comeback shields', 'Item vote', 'Awards', 'Jump pads', 'Spikes', 'Crumbling platforms'];
const MATCH_ONLY = ['Comeback shields', 'Item vote', 'Awards', 'New map every round', 'Sudden death'];
const summary = (page) => page.locator('#advanced-summary');

// Fills in the names, and leaves every other field as it is at first
async function fillNames(page) {
  await page.getByLabel('Room Name').fill('Browser test');
  await page.getByLabel('Your Name').fill('Alice');
}

test('the create form keeps Room Name, Your Name, Select Map, First to and Teams, and the rest is in the window of advanced options', async ({ page }) => {
  await openCreateForm(page);
  for (const field of ['Room Name', 'Your Name', 'Select Map', 'First to', 'Teams']) await expect(page.getByLabel(field)).toBeVisible();
  for (const field of ['New map every round', 'Sudden death', 'Item Drop Rate', ...FEATURES]) await expect(page.getByLabel(field)).toHaveCount(0);
  await expect(advancedOptions(page)).toHaveCount(0);
  const open = page.getByRole('button', { name: 'Advanced options' });
  await expect(open).toHaveAccessibleDescription('Default settings');

  await openAdvancedOptions(page);
  for (const label of FEATURES) {
    await expect(page.getByLabel(label)).toBeChecked();
    await expect(page.getByLabel(label)).toBeEnabled();
  }
  await expect(page.getByLabel('Items', { exact: true })).toHaveValue('all');
  await expect(page.getByLabel('Item Drop Rate')).toHaveValue('10');
  // Escape closes it too
  await page.keyboard.press('Escape');
  await expect(advancedOptions(page)).toHaveCount(0);
});

test('with no change in the window of advanced options the create form sends the request it always did', async ({ page }) => {
  await openCreateForm(page);
  await fillNames(page);
  await openAdvancedOptions(page);
  await applyAdvancedOptions(page);
  await expect(summary(page)).toHaveText('Default settings');
  expect(await startedRequest(page)).toEqual({
    playerName: 'Alice', roomName: 'Browser test', mapType: 'tower_1', roundsToWin: 5,
    mapRotation: true, suddenDeath: false, teams: false, itemDrops: true, itemDropIntervalSec: 10,
  });
});

test('unticking spikes and awards sends them as disabledFeatures, and the line counts two changes', async ({ page }) => {
  await openCreateForm(page);
  await fillNames(page);
  await openAdvancedOptions(page);
  await page.getByLabel('Spikes').uncheck();
  await page.getByLabel('Awards').uncheck();
  await applyAdvancedOptions(page);
  await expect(summary(page)).toHaveText('2 settings changed');
  expect(await startedRequest(page)).toEqual({
    playerName: 'Alice', roomName: 'Browser test', mapType: 'tower_1', roundsToWin: 5,
    mapRotation: true, suddenDeath: false, teams: false, itemDrops: true, itemDropIntervalSec: 10,
    disabledFeatures: ['awards', 'spikes'],
  });
});

test('in free play the settings of a match are disabled and not sent, and come back with rounds', async ({ page }) => {
  await openCreateForm(page);
  await fillNames(page);
  await openAdvancedOptions(page);
  await page.getByLabel('Sudden death').check();
  for (const label of ['Item vote', 'Awards', 'Spikes']) await page.getByLabel(label).uncheck();
  await applyAdvancedOptions(page);
  await expect(summary(page)).toHaveText('4 settings changed');

  await page.getByLabel('First to').selectOption('Free play (no rounds)');
  await expect(summary(page)).toHaveText('1 setting changed');
  await openAdvancedOptions(page);
  for (const label of MATCH_ONLY) {
    await expect(page.getByLabel(label)).not.toBeChecked();
    await expect(page.getByLabel(label)).toBeDisabled();
  }
  await expect(page.getByLabel('Spikes')).not.toBeChecked();
  await expect(page.getByLabel('Spikes')).toBeEnabled();
  await expect(page.getByLabel('Jump pads')).toBeChecked();
  await applyAdvancedOptions(page);

  // Their choices come back with the rounds
  await page.getByLabel('First to').selectOption('3 rounds');
  await expect(summary(page)).toHaveText('4 settings changed');
  await openAdvancedOptions(page);
  for (const [label, checked] of [['New map every round', true], ['Sudden death', true], ['Comeback shields', true], ['Item vote', false], ['Awards', false]]) {
    await expect(page.getByLabel(label)).toBeChecked({ checked });
    await expect(page.getByLabel(label)).toBeEnabled();
  }
  await applyAdvancedOptions(page);

  await page.getByLabel('First to').selectOption('Free play (no rounds)');
  expect(await startedRequest(page)).toEqual({
    playerName: 'Alice', roomName: 'Browser test', mapType: 'tower_1', roundsToWin: 0,
    mapRotation: false, suddenDeath: false, teams: false, itemDrops: true, itemDropIntervalSec: 10,
    disabledFeatures: ['spikes'],
  });
});

for (const { name, options, want } of [
  { name: 'ticked', options: { mapRotation: true }, want: { mapRotation: true, roundsToWin: 5 } },
  { name: 'unticked', options: {}, want: { mapRotation: false, roundsToWin: 5 } },
  { name: 'in free play', options: { mapRotation: true, firstTo: 'Free play (no rounds)' }, want: { mapRotation: false, roundsToWin: 0 } },
]) {
  test(`the create form sends mapRotation ${name}`, async ({ page }) => {
    await openCreateForm(page);
    await fillCreateForm(page, 'Alice', options);
    expect(await startedRequest(page)).toMatchObject(want);
  });
}

test('with a new map every round, two players play round 2 on another map', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', mapRotation: true });
  const pages = [alice, bob];
  const first = await heldMap(alice);
  expect(first.blocks.length).toBeGreaterThan(0);
  for (const page of pages) await expect.poll(() => heldMap(page)).toEqual(first);

  await expectPlaying(alice);
  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  await expectShown(pages, 'Alice  1', 'Bob  0');

  // Round 2, on another map with another theme, the same for both
  for (const page of pages) {
    await expect.poll(() => page.evaluate(() => window.gameInstance.gameStateManager.match?.round)).toBe(2);
  }
  const second = await heldMap(alice);
  expect(second.blocks).not.toEqual(first.blocks);
  expect(second.theme).not.toEqual(first.theme);
  await expect.poll(() => heldMap(bob)).toEqual(second);
  await expect.poll(() => alice.evaluate(() => window.gameInstance.gameStateManager.blockLayer.isBackdropLoaded())).toBe(true);

  // And they can play it
  await expectPlaying(alice);
  await expectMovesEitherWay(alice, 'Alice', bob);
  await expectMovesEitherWay(bob, 'Bob', alice);
});

test('at the end of a match the game master presses O, sets first to 3 and resumes, and the next match is to 3', async ({ newPlayerPage }) => {
  const { alice, bob } = await startOneRoundMatch(newPlayerPage);
  await expectPlaying(alice);
  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  await expectShown([alice, bob], 'Alice wins the match');

  await alice.keyboard.press('o');
  await expect(advancedOptions(alice)).toBeVisible();
  await expectShown([bob], 'Alice wins the match', 'The game master is changing the settings');
  await advancedOptions(alice).getByLabel('First to').selectOption('3 rounds');
  await applyAdvancedOptions(alice);
  await expect.poll(async () => (await heldRoom(alice)).settings?.roundsToWin).toBe(3);
  await expect.poll(async () => (await heldRoom(bob)).phase).toBe('paused');
  // The window opens again with Resume while the pause lasts, and Resume drops a change not sent
  await openRoomSettings(alice);
  const sent = [];
  alice.on('request', (request) => { if (request.method() === 'PUT' && request.url().endsWith('/settings')) sent.push(request.url()); });
  await advancedOptions(alice).getByLabel('First to').selectOption('5 rounds');
  await advancedOptions(alice).getByRole('button', { name: 'Resume' }).click();
  await expect(advancedOptions(alice)).toHaveCount(0);
  expect(sent).toEqual([]);

  await expect.poll(() => heldRoom(bob)).toEqual(expect.objectContaining({ roundsToWin: 3, phase: expect.stringMatching(/^(countdown|playing)$/) }));
  expect((await heldRoom(bob)).settings.roundsToWin).toBe(3);
});

test('the game master saves a change during a round: it waits for the next round, both pages say so, and the window opens on it', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', items: 'No items' });
  const pages = [alice, bob];
  await expectPlaying(alice);
  await openRoomSettings(alice);
  await expect(advancedOptions(alice).getByText('A change applies next round; the room name changes at once')).toBeVisible();
  await advancedOptions(alice).getByLabel('Spikes', { exact: true }).uncheck();
  await applyAdvancedOptions(alice);

  for (const page of pages) {
    await expect(page.getByText('Settings change next round')).toBeVisible();
    await expect.poll(async () => (await heldRoom(page)).pendingSettings?.disabledFeatures).toEqual(['spikes']);
    const held = await heldRoom(page);
    expect(held.settings.disabledFeatures).toBeUndefined();
    expect(held.phase).toMatch(/^(countdown|playing)$/);
  }
  // Both windows open on the change that waits
  await openRoomSettings(alice);
  await expect(advancedOptions(alice).getByLabel('Spikes', { exact: true })).not.toBeChecked();
  await expect(advancedOptions(alice).getByText('These settings wait for the next round')).toBeVisible();
  await cancelAdvancedOptions(alice);
  await openRoomSettings(bob);
  await expect(advancedOptions(bob).getByLabel('Spikes', { exact: true })).not.toBeChecked();
  await closeAdvancedOptions(bob);

  // The next round plays by it, and nothing waits any more
  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  await expectShown(pages, 'Alice wins the round');
  for (const page of pages) {
    await expect.poll(async () => (await heldRoom(page)).settings?.disabledFeatures).toEqual(['spikes']);
    await expect(page.getByText('Settings change next round')).toHaveCount(0);
    expect((await heldRoom(page)).pendingSettings).toBeNull();
  }
});

test('in free play with two players the game master chooses first to 3, and OK starts the countdown of round 1', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: 'Free play (no rounds)', items: 'No items' });
  const pages = [alice, bob];
  for (const page of pages) expect((await heldRoom(page)).phase).toBeNull();

  await openRoomSettings(alice);
  const firstTo = advancedOptions(alice).getByLabel('First to');
  await expect(firstTo).toHaveValue('0');
  // The settings of a match follow the choice, not the room
  await expect(advancedOptions(alice).getByLabel('Sudden death')).toBeDisabled();
  await firstTo.selectOption('3 rounds');
  await expect(advancedOptions(alice).getByLabel('Sudden death')).toBeEnabled();
  await applyAdvancedOptions(alice);

  for (const page of pages) {
    await expect.poll(async () => {
      const { phase, roundsToWin } = await heldRoom(page);
      return { phase, roundsToWin };
    }, { timeout: 3_000 }).toEqual({ phase: expect.stringMatching(/^(countdown|playing)$/), roundsToWin: 3 });
    expect(await page.evaluate(() => window.gameInstance.gameStateManager.match.round)).toBe(1);
  }
  await expectShown(pages, 'Alice  0', 'Bob  0');
});

test('in a match the game master chooses free play during a round: the round finishes, then everyone respawns with no score, and respawns on the free play timer', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds', items: 'No items' });
  const pages = [alice, bob];
  await expectPlaying(alice);
  await openRoomSettings(alice);
  await advancedOptions(alice).getByLabel('First to').selectOption('Free play (no rounds)');
  await expect(advancedOptions(alice).getByLabel('Sudden death')).toBeDisabled();
  await applyAdvancedOptions(alice);
  for (const page of pages) {
    await expect(page.getByText('Settings change next round')).toBeVisible();
    expect((await heldRoom(page)).phase).toBe('playing');
  }

  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  await expectShown(pages, 'Alice wins the round', 'Alice  1');

  // The next round would start 3 s after the win: free play starts instead
  for (const page of pages) {
    await expect.poll(async () => (await heldRoom(page)).phase, { timeout: 6_000 }).toBeNull();
    await expect.poll(async () => (await heldPlayers(page)).map(({ name, dead }) => ({ name, dead })))
      .toEqual([{ name: 'Alice', dead: false }, { name: 'Bob', dead: false }]);
    await expect(page.getByText('Settings change next round')).toHaveCount(0);
    const texts = await shownTexts(page);
    expect(texts.filter(text => /^(Alice|Bob) {2}\d|second player|wins|Draw|Replay|^[321]$|Go!/.test(text))).toEqual([]);
    expect((await heldRoom(page)).settings.roundsToWin).toBeUndefined();
  }

  // A killed player respawns 5 s later, as in free play
  await expectOnGround(alice);
  await shoot(alice, 'Alice', 'Bob');
  const bobDead = async () => (await heldPlayers(alice)).find(player => player.name === 'Bob').dead;
  await expect.poll(bobDead).toBe(true);
  await expect.poll(bobDead, { timeout: 8_000 }).toBe(false);
});

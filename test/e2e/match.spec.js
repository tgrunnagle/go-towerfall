import {
  aimAt, DRAW_MS, expect, expectOnGround, expectPlayers, expectPlaying, expectShown, fillCreateForm, heldMap, heldPlayers,
  OPEN_MAP_TYPE, openCreateForm, shownTexts, startTwoPlayerGame, test,
} from './game.js';

// Points the mouse of shooter at target and shoots at full charge. Both stand on the ground.
async function shoot(page, shooter, target) {
  const { from, angle } = await aimAt(page, shooter, target);
  const mouse = await page.evaluate(({ x, y }) => {
    const { canvas, canvasSizeX, canvasSizeY } = window.gameInstance;
    const rect = canvas.getBoundingClientRect();
    return {
      x: rect.left + canvas.clientLeft + x * canvas.clientWidth / canvasSizeX,
      y: rect.top + canvas.clientTop + y * canvas.clientHeight / canvasSizeY,
    };
  }, { x: from.x + 300 * Math.cos(angle), y: from.y + 300 * Math.sin(angle) });

  await page.mouse.move(mouse.x, mouse.y);
  await page.mouse.down();
  await page.waitForTimeout(DRAW_MS);
  await page.mouse.up();
}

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

// What the create form sends to the server when it is submitted
async function sentCreateRequest(page) {
  const request = page.waitForRequest(request => request.url().endsWith('/api/createGame') && request.method() === 'POST');
  await page.getByRole('button', { name: 'Start Game' }).click();
  return (await request).postDataJSON();
}

test('the create form offers a new map every round, ticked at first and off in free play', async ({ page }) => {
  await openCreateForm(page);
  const rotation = page.getByLabel('New map every round');
  const hint = page.getByText('The map of the first round');
  await expect(rotation).toBeChecked();
  await expect(rotation).toBeEnabled();
  await expect(hint).toBeVisible();

  await page.getByLabel('First to').selectOption('Free play (no rounds)');
  await expect(rotation).not.toBeChecked();
  await expect(rotation).toBeDisabled();
  await expect(hint).toBeHidden();

  // The choice comes back with the rounds
  await page.getByLabel('First to').selectOption('3 rounds');
  await expect(rotation).toBeChecked();
  await rotation.uncheck();
  await expect(hint).toBeHidden();
});

for (const { name, options, want } of [
  { name: 'ticked', options: { mapRotation: true }, want: { mapRotation: true, roundsToWin: 5 } },
  { name: 'unticked', options: {}, want: { mapRotation: false, roundsToWin: 5 } },
  { name: 'in free play', options: { mapRotation: true, firstTo: 'Free play (no rounds)' }, want: { mapRotation: false, roundsToWin: 0 } },
]) {
  test(`the create form sends mapRotation ${name}`, async ({ page }) => {
    await openCreateForm(page);
    await fillCreateForm(page, 'Alice', options);
    expect(await sentCreateRequest(page)).toMatchObject(want);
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

import {
  aimAt, DRAW_MS, expect, expectOnGround, expectPlayers, expectPlaying, expectShown, heldPlayers, OPEN_MAP_TYPE, openCreateForm,
  shownTexts, startTwoPlayerGame, test,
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

test('two players play a match to its end, and both see the winner and the awards', async ({ newPlayerPage }) => {
  // Three rounds, each with its countdown and the 3 s after the winning kill
  test.setTimeout(60_000);
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds' });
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

test('a free-play game shows no score', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { firstTo: 'Free play (no rounds)' });
  for (const page of [alice, bob]) {
    await expectPlayers(page, ['Alice', 'Bob']);
    const texts = await shownTexts(page);
    expect(texts).toEqual(expect.arrayContaining(['Alice', 'Bob']));
    expect(texts.filter(text => /^(Alice|Bob) {2}\d|second player|wins|Draw/.test(text))).toEqual([]);
  }
});

import { expect, expectPlayers, heldPlayers, openCreateForm, startTwoPlayerGame, test } from './game.js';

// Flat ground with nothing on it, and a spawn point at each end
const OPEN_MAP_TYPE = 'default';

// The server's arrow at full charge, in game pixels and seconds
const ARROW_SPEED = 800;
const ARROW_GRAVITY = 400;
const FULL_CHARGE_MS = 800;

// The texts the game draws in one frame
const shownTexts = (page) => page.evaluate(() => new Promise((resolve) => {
  const { ctx } = window.gameInstance;
  const texts = [];
  // The game has requested its callback for this frame and the next one before these run
  requestAnimationFrame(() => {
    ctx.fillText = function (text, ...args) {
      texts.push(text);
      CanvasRenderingContext2D.prototype.fillText.call(this, text, ...args);
    };
    requestAnimationFrame(() => {
      delete ctx.fillText;
      resolve(texts);
    });
  });
}));

// Both pages show the texts. They are checked at once, since the result of a round is
// shown for 2 s only
const expectShown = (pages, ...texts) => Promise.all(pages.map(page =>
  expect.poll(() => shownTexts(page), { intervals: [100] }).toEqual(expect.arrayContaining(texts))));

// Points the mouse of shooter at target, as high above it as the arrow falls on its way,
// and shoots at full charge. Both stand on the ground.
async function shoot(page, shooter, target) {
  const held = await heldPlayers(page);
  const [from, to] = [shooter, target].map(name => held.find(player => player.name === name));
  const distance = Math.abs(to.x - from.x);
  const angle = Math.asin(distance * ARROW_GRAVITY / ARROW_SPEED ** 2) / 2;
  const aim = {
    x: from.x + Math.sign(to.x - from.x) * 300 * Math.cos(angle),
    y: from.y - 300 * Math.sin(angle),
  };
  const mouse = await page.evaluate(({ x, y }) => {
    const { canvas, canvasSizeX, canvasSizeY } = window.gameInstance;
    const rect = canvas.getBoundingClientRect();
    return {
      x: rect.left + canvas.clientLeft + x * canvas.clientWidth / canvasSizeX,
      y: rect.top + canvas.clientTop + y * canvas.clientHeight / canvasSizeY,
    };
  }, aim);

  await page.mouse.move(mouse.x, mouse.y);
  await page.mouse.down();
  await page.waitForTimeout(FULL_CHARGE_MS + 200); // well before the shot breaks
  await page.mouse.up();
}

test('the lobby offers a match to 3, 5 or 10 rounds or free play, and preselects 5', async ({ page }) => {
  await openCreateForm(page);
  const firstTo = page.getByLabel('First to');
  await expect(firstTo).toHaveValue('5');
  await expect(firstTo.getByRole('option')).toHaveText(['3 rounds', '5 rounds', '10 rounds', 'Free play (no rounds)']);
});

test('two players play a round, and both see the score', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage, { mapType: OPEN_MAP_TYPE, firstTo: '3 rounds' });
  const pages = [alice, bob];
  await expectShown(pages, 'Alice  0', 'Bob  0');

  // They spawn in the air
  const heights = async () => (await heldPlayers(alice)).map(({ y }) => Math.round(y));
  await expect.poll(heights).toEqual([540, 540]);
  await shoot(alice, 'Alice', 'Bob');
  await expectShown(pages, 'Alice wins the round', 'Alice  1', 'Bob  0');

  for (const page of pages) {
    await expect.poll(async () => (await heldPlayers(page)).map(({ name, dead }) => ({ name, dead })))
      .toEqual([{ name: 'Alice', dead: false }, { name: 'Bob', dead: false }]);
    const texts = await shownTexts(page);
    expect(texts).toEqual(expect.arrayContaining(['Alice  1', 'Bob  0']));
    expect(texts).not.toContain('Alice wins the round');
  }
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

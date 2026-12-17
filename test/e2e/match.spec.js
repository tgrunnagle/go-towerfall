import {
  aimAt, DRAW_MS, expect, expectOnGround, expectPlayers, expectShown, heldPlayers, OPEN_MAP_TYPE, openCreateForm, shownTexts,
  startTwoPlayerGame, test,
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

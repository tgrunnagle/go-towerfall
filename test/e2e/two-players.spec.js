import {
  createGame, expect, expectInGame, expectPlayers, fillCreateForm, fillJoinForm, heldPlayers, openCreateForm,
  startTwoPlayerGame, submitJoinForm, test,
} from './game.js';

const playerX = async (page, name) => (await heldPlayers(page)).find(player => player.name === name)?.x;

// Reports, for each player, whether the canvas is opaque at its centre and
// whether the area around it differs from the backdrop and blocks alone. The
// backdrop is opaque everywhere, so the first check alone would pass with no
// player drawn.
const drawnPlayers = (page) => page.evaluate(() => new Promise((resolve) => {
  // The game requested its callback for this frame first, so it has already
  // drawn when this one runs
  requestAnimationFrame((timestamp) => {
    const { canvas, ctx, canvasSizeX, canvasSizeY, gameStateManager } = window.gameInstance;
    const objects = Object.values(gameStateManager.gameObjects);

    const background = document.createElement('canvas');
    background.width = canvas.width;
    background.height = canvas.height;
    const backgroundCtx = background.getContext('2d');
    backgroundCtx.setTransform(ctx.getTransform());
    const blocks = objects.filter(object => object.serverState.objectType === 'block');
    gameStateManager.blockLayer.render(backgroundCtx, blocks, canvasSizeX, canvasSizeY);

    const players = objects.filter(object => object.serverState.objectType === 'player');
    resolve(players.map((player) => {
      const { predictedX, predictedY } = player.interpPosition(timestamp);
      const centre = ctx.getTransform().transformPoint({ x: predictedX, y: predictedY });
      const [x, y] = [Math.floor(centre.x), Math.floor(centre.y)];
      const area = [x - 5, y - 5, 11, 11];
      const shown = ctx.getImageData(...area).data;
      const behind = backgroundCtx.getImageData(...area).data;
      return {
        name: player.serverState.name,
        centreIsOpaque: ctx.getImageData(x, y, 1, 1).data[3] > 0,
        differsFromBackground: shown.some((value, i) => value !== behind[i]),
      };
    }).sort((a, b) => a.name.localeCompare(b.name)));
  });
}));

test('a second player joins with the displayed code and password, and both see both players', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage);

  for (const page of [alice, bob]) {
    await expect.poll(() => drawnPlayers(page)).toEqual([
      { name: 'Alice', centreIsOpaque: true, differsFromBackground: true },
      { name: 'Bob', centreIsOpaque: true, differsFromBackground: true },
    ]);
  }
});

test('a player who holds a movement key moves in the other browser', async ({ newPlayerPage }) => {
  const { alice, bob } = await startTwoPlayerGame(newPlayerPage);
  const startX = await playerX(bob, 'Alice');
  const middleX = await bob.evaluate(() => window.gameInstance.canvasSizeX / 2);
  const [key, direction] = startX < middleX ? ['d', 1] : ['a', -1];

  await alice.keyboard.down(key);
  await expect.poll(async () => (await playerX(bob, 'Alice') - startX) * direction).toBeGreaterThan(40);
  await alice.keyboard.up(key);
});

test('a wrong password shows an error in the lobby, and the right one then joins', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  const bob = await newPlayerPage();
  const { code, password } = await createGame(alice, 'Alice');

  await fillJoinForm(bob, 'Bob', { code, password: `${password}-wrong` });
  await submitJoinForm(bob);
  await expect(bob.getByText('invalid room password')).toBeVisible();
  await expect(bob).toHaveURL('/');
  await expect(bob.getByRole('button', { name: 'Join Game', exact: true })).toBeEnabled();

  // The same form with only the password changed, so the password was the cause
  await bob.getByLabel('Room Password').fill(password);
  await submitJoinForm(bob);
  await expectInGame(bob, 'Bob');
  await expectPlayers(bob, ['Alice', 'Bob']);
});

test('a create shows why the server refused it, or that there was no answer, and can be sent again', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  const start = alice.getByRole('button', { name: 'Start Game' });
  const refusal = alice.getByText('The server is full, try again later');
  const noAnswer = alice.getByText('Failed to connect to server');
  const answerCreatesWith = (handler) => alice.route('**/api/createGame', handler, { times: 1 });
  await openCreateForm(alice);
  await fillCreateForm(alice, 'Alice');

  await answerCreatesWith(route => route.fulfill({
    status: 503,
    headers: { 'Access-Control-Allow-Origin': '*' },
    json: { success: false, error: 'The server is full, try again later' },
  }));
  await start.click();
  await expect(refusal).toBeVisible();
  await expect(start).toBeEnabled();

  await answerCreatesWith(route => route.abort());
  await start.click();
  await expect(noAnswer).toBeVisible();
  await expect(refusal).toBeHidden();
  await expect(start).toBeEnabled();

  // The server itself answers this one
  await start.click();
  await expectInGame(alice, 'Alice');
});

test('the controls are collapsed until opened', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice');
  const toggle = alice.getByText('Controls', { exact: true });
  const instructions = alice.getByText('to dash towards the held keys');
  await expect(toggle).toBeVisible();
  await expect(instructions).toBeHidden();

  await toggle.click();
  await expect(instructions).toBeVisible();
  // Space dashes, and must not press the toggle that the click focused
  await alice.keyboard.press('Space');
  await expect(instructions).toBeVisible();

  await toggle.click();
  await expect(instructions).toBeHidden();
});

test('mute, reload and unmute', async ({ newPlayerPage }) => {
  const alice = await newPlayerPage();
  await createGame(alice, 'Alice');
  const mute = alice.getByRole('button', { name: 'Mute (M)', exact: true });
  const unmute = alice.getByRole('button', { name: 'Unmute (M)', exact: true });
  const isMuted = () => alice.evaluate(() => window.gameInstance.isMuted());
  const reload = async () => {
    await alice.reload();
    await expectInGame(alice, 'Alice');
  };
  await expect(mute).toBeVisible();

  await alice.keyboard.press('m');
  await expect(unmute).toBeVisible();
  await reload();
  await expect(unmute).toBeVisible();
  expect(await isMuted()).toBe(true);

  await unmute.click();
  await expect(mute).toBeVisible();
  await reload();
  await expect(mute).toBeVisible();
  expect(await isMuted()).toBe(false);
});

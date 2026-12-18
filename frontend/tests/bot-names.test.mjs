import assert from 'node:assert/strict';
import { test } from 'node:test';

import { nextBotName } from '../src/botNames.js';

const bots = (...names) => names.map((playerName, i) => ({ botId: `bot_${i}`, playerName }));

test('the first bot is Bot 1', () => {
  assert.equal(nextBotName([]), 'Bot 1');
});

test('the next bot has the lowest number that no bot has', () => {
  assert.equal(nextBotName(bots('Bot 1', 'Bot 2')), 'Bot 3');
  assert.equal(nextBotName(bots('Bot 2', 'Bot 3')), 'Bot 1');
  assert.equal(nextBotName(bots('Bot 3', 'Bot 1')), 'Bot 2');
});

test('only names of the form "Bot N" take a number', () => {
  assert.equal(nextBotName(bots('Robot', 'Bot 01', 'bot 1', 'Bot')), 'Bot 1');
});

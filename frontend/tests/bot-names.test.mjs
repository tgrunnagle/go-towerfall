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

test('a name with a difficulty mark takes its number (AC1.4 of #490)', () => {
  assert.equal(nextBotName(bots('Bot 1 (E)', 'Bot 3 (H)')), 'Bot 2');
  assert.equal(nextBotName(bots('Bot 1 (E)', 'Bot 2')), 'Bot 3');
  assert.equal(nextBotName(bots('Bot 1 (E)', 'Bot 2 (M)', 'Bot 3 (H)')), 'Bot 4');
});

test('only names of the form "Bot N", with or without a mark, take a number', () => {
  assert.equal(nextBotName(bots('Robot', 'Bot 01', 'bot 1', 'Bot', 'Bot (E)', 'Bot 1 (X)', 'Bot 1(H)')), 'Bot 1');
});

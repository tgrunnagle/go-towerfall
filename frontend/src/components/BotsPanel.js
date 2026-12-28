import React, { useCallback, useEffect, useRef, useState } from 'react';
import { addBot, listBots, removeBot } from '@/Api';
import { nextBotName } from '@/botNames';

// How often the list is asked for, so that the page shows what others did
const LIST_INTERVAL_MS = 10000;

// The key of the add request among those that run
const ADD = 'add';

// The difficulties a bot can have, as the server and the page name them
const DIFFICULTIES = [
  { value: 'easy', label: 'Easy' },
  { value: 'medium', label: 'Medium' },
  { value: 'hard', label: 'Hard' },
];

// The error to show for a refused request: the server's own, if it gave one
const errorOf = (err) => err.response?.data?.error || 'The request failed';

// The room's bots and the requests that change them. It asks for the list for as long as the page
// that calls it is open. list is null while it cannot be had, as without the Bot Service
export const useBots = (roomId, playerToken) => {
  // null while the list cannot be had
  const [bots, setBots] = useState(null);
  // The keys of the requests that run: ADD and the IDs of bots being removed
  const [running, setRunning] = useState(() => new Set());
  const [error, setError] = useState(null);
  // The difficulty of the bot that "Add bot" adds
  const [difficulty, setDifficulty] = useState('medium');

  // Counts the requests for the list, so that only the newest one's answer is shown
  const latestList = useRef(0);

  const refresh = useCallback(async () => {
    const request = ++latestList.current;
    let list = null;
    try {
      list = await listBots(roomId, playerToken);
    } catch {
      // The bots are not shown until the list can be had again
    }
    if (request === latestList.current) setBots(list);
  }, [roomId, playerToken]);

  useEffect(() => {
    const lists = latestList;
    refresh();
    const timer = setInterval(refresh, LIST_INTERVAL_MS);
    return () => {
      clearInterval(timer);
      // An answer that comes after this is not shown
      lists.current++;
    };
  }, [refresh]);

  // Runs one request of a button, with its button disabled until the list after it is there, so
  // that the name of the next bot counts the bot just added
  const run = async (key, request) => {
    setRunning(keys => new Set(keys).add(key));
    setError(null);
    try {
      await request();
    } catch (err) {
      setError(errorOf(err));
    }
    await refresh();
    setRunning(keys => {
      const rest = new Set(keys);
      rest.delete(key);
      return rest;
    });
  };

  // A clicked button gives up the focus, so that Space dashes and does not press it again
  const add = (event) => {
    event.currentTarget.blur();
    const playerName = nextBotName(bots ?? []);
    run(ADD, () => addBot(roomId, playerToken, { difficulty, playerName }));
  };

  const remove = (event, botId) => {
    event.currentTarget.blur();
    run(botId, () => removeBot(roomId, playerToken, botId));
  };

  return { list: bots, running, error, difficulty, setDifficulty, add, remove };
};

// The "Bots" section of the window of bots and teams: the room's bots, one below the other, for
// everybody in the game, and for the game master buttons to add and remove them. bots is what
// useBots returned, whose list is there
const BotsPanel = ({ bots, isGameMaster }) => (
  <section aria-labelledby="bots-title">
    <h3 id="bots-title">Bots</h3>
    {bots.list.length === 0 ? <p className="hint">No bots yet</p> : (
      <ul className="members-list" aria-labelledby="bots-title">
        {bots.list.map(bot => (
          <li key={bot.botId}>
            <strong>{bot.playerName}</strong>
            {isGameMaster && (
              <button
                type="button"
                className="btn"
                aria-label={`Remove ${bot.playerName}`}
                disabled={bots.running.has(bot.botId)}
                onClick={(event) => bots.remove(event, bot.botId)}
              >
                Remove
              </button>
            )}
          </li>
        ))}
      </ul>
    )}
    {isGameMaster && (
      <div className="bots-add">
        <label htmlFor="bots-difficulty">Difficulty</label>
        <select
          id="bots-difficulty"
          value={bots.difficulty}
          // As a clicked button, so that the keys of the game do not change it
          onChange={(event) => {
            bots.setDifficulty(event.target.value);
            event.target.blur();
          }}
        >
          {DIFFICULTIES.map(({ value, label }) => (
            <option key={value} value={value}>{label}</option>
          ))}
        </select>
        <button type="button" className="btn" disabled={bots.running.has(ADD)} onClick={bots.add}>
          Add bot
        </button>
      </div>
    )}
    {bots.error && <p className="error" role="alert">{bots.error}</p>}
  </section>
);

export default BotsPanel;

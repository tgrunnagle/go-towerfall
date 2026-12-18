import React, { useState } from 'react';
import { setPlayerTeam } from '@/Api';

// The teams, 1 and 2, and their names as the game draws them (Constants.TEAM_NAMES in
// public/Constants.js, which src/ cannot import)
const TEAMS = [1, 2];
const TEAM_NAMES = { 1: 'Orange', 2: 'Blue' };

// The team that is not team
const otherTeam = (team) => TEAMS.find(other => other !== team);

// The error to show for a refused request: the server's own, if it gave one
const errorOf = (err) => err.response?.data?.error || 'The request failed';

// The "Teams" section of the game page, in a match room with teams: the players of each team, as
// the newest full update has them, for everybody in the game, and for the game master a button
// per player that moves it to the other team. The server decides whether a move is allowed now
// and says why not, as while a round is played.
const TeamsPanel = ({ roomId, playerToken, teams, isGameMaster }) => {
  // The IDs of the players whose move runs
  const [running, setRunning] = useState(() => new Set());
  const [error, setError] = useState(null);

  // A clicked button gives up the focus, so that Space dashes and does not press it again. The
  // full update after a move shows the new team
  const handleSwitch = async (event, player) => {
    event.currentTarget.blur();
    setRunning(ids => new Set(ids).add(player.playerId));
    setError(null);
    try {
      await setPlayerTeam(roomId, playerToken, player.playerId, otherTeam(player.team));
    } catch (err) {
      setError(errorOf(err));
    }
    setRunning(ids => {
      const rest = new Set(ids);
      rest.delete(player.playerId);
      return rest;
    });
  };

  return (
    <section className="teams-panel" aria-label="Teams">
      {TEAMS.map(team => (
        <div key={team} className="teams-team">
          <span className={`teams-title teams-title-${team}`} id={`teams-title-${team}`}>{TEAM_NAMES[team]}:</span>
          <ul className="teams-list" aria-labelledby={`teams-title-${team}`}>
            {teams.filter(player => player.team === team).map(player => (
              <li key={player.playerId}>
                <strong>{player.name}</strong>
                {isGameMaster && (
                  <button
                    type="button"
                    className="btn teams-button"
                    aria-label={`Switch team of ${player.name}`}
                    disabled={running.has(player.playerId)}
                    onClick={(event) => handleSwitch(event, player)}
                  >
                    Switch team
                  </button>
                )}
              </li>
            ))}
          </ul>
        </div>
      ))}
      {error && <span className="teams-error" role="alert">{error}</span>}
    </section>
  );
};

export default TeamsPanel;

import React, { useState, useCallback, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { getMaps, getItems, createGame, joinGame } from '../Api';
import AdvancedOptionsDialog, {
  DEFAULT_OPTIONS, MAX_ROOM_NAME_LENGTH, noItemTicked, requestSettings, settingsSummary,
} from '../components/AdvancedOptionsDialog';
import MapPreview from '../components/MapPreview';
import './LandingPage.css';

// Map preselected when creating a game, if the server offers it
const PRESELECTED_MAP_TYPE = 'tower_1';

// Round wins that win a match, offered when creating a game. 0 is free play, with no rounds
const ROUNDS_TO_WIN_OPTIONS = [
  { value: 3, label: '3 rounds' },
  { value: 5, label: '5 rounds' },
  { value: 10, label: '10 rounds' },
  { value: 0, label: 'Free play (no rounds)' },
];
const PRESELECTED_ROUNDS_TO_WIN = 5;

// Who plays against whom in a match, offered when creating a game
const EVERYONE_FOR_THEMSELVES = 'solo';
const TWO_TEAMS = 'teams';

// The server refuses a longer player name
const MAX_PLAYER_NAME_LENGTH = 64;

// The waits before the second and the third try of a failed load of the maps
const MAP_LOAD_RETRY_DELAYS_MS = [1000, 2000];

// A 4xx is the server's answer, which a retry would not change. A timeout, a network error and
// a 5xx may pass, so those are tried again
const isClientError = (error) => {
  const status = error.response?.status;
  return status >= 400 && status < 500;
};

// Where the load of the maps stands
const MAPS_LOADING = 'loading';
const MAPS_FAILED = 'failed';
const MAPS_READY = 'ready';

// What the lobby shows when a request fails: the server's reason, if it answered with one
const failureText = (error) => {
  const reason = error.response?.data?.error;
  return reason && typeof reason === 'string' ? reason : 'Failed to connect to server';
};

const LandingPage = () => {
  const navigate = useNavigate();
  
  const [activeOption, setActiveOption] = useState(null);
  const [roomName, setRoomName] = useState('');
  const [roomCode, setRoomCode] = useState('');
  const [playerName, setPlayerName] = useState('');
  const [roomPassword, setRoomPassword] = useState('');
  const [isSpectator, setIsSpectator] = useState(false);
  const [error, setError] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [maps, setMaps] = useState([]);
  const [selectedMap, setSelectedMap] = useState('');
  // Kept apart from error, the forms' own, which they set and clear
  const [mapsStatus, setMapsStatus] = useState(MAPS_LOADING);
  // Counts the presses of Retry, each of which loads the maps again
  const [mapLoads, setMapLoads] = useState(0);
  const [roundsToWin, setRoundsToWin] = useState(PRESELECTED_ROUNDS_TO_WIN);
  const [wantsTeams, setWantsTeams] = useState(false);
  // The choices of the window of advanced options in effect: map rotation, sudden death, items
  // and the optional features. They stay while it is closed
  const [advancedOptions, setAdvancedOptions] = useState(DEFAULT_OPTIONS);
  // The choices of the open window, which OK puts in effect and Cancel drops, null while it is closed
  const [advancedDraft, setAdvancedDraft] = useState(null);
  const advancedOpen = advancedDraft !== null;
  const [items, setItems] = useState([]);
  const [itemsFailed, setItemsFailed] = useState(false);

  // Free play has no rounds, so none of the settings of a match
  const isMatch = roundsToWin > 0;
  // Free play has no rounds for a team to win
  const teams = isMatch && wantsTeams;
  const withoutItems = noItemTicked(advancedOptions, items);
  const mapRotation = isMatch && advancedOptions.mapRotation;
  const changeAdvancedDraft = (patch) => setAdvancedDraft(draft => ({ ...draft, ...patch }));
  const applyAdvancedDraft = () => {
    setAdvancedOptions(advancedDraft);
    setAdvancedDraft(null);
  };
  const previewedMap = activeOption === 'create' ? maps.find(map => map.type === selectedMap) : undefined;

  useEffect(() => {
    // Leaving the page cancels a retry that is waiting, and drops the answer of a try under way
    let cancelled = false;
    let retryTimer;

    const loadMaps = async (tries) => {
      try {
        const maps = await getMaps();
        if (cancelled) return;
        setMaps(maps);
        if (maps.length > 0) {
          const preselected = maps.find(map => map.type === PRESELECTED_MAP_TYPE) || maps[0];
          setSelectedMap(preselected.type);
        }
        setMapsStatus(MAPS_READY);
      } catch (error) {
        if (cancelled) return;
        console.error('Error loading maps:', error);
        if (tries <= MAP_LOAD_RETRY_DELAYS_MS.length && !isClientError(error)) {
          retryTimer = setTimeout(() => loadMaps(tries + 1), MAP_LOAD_RETRY_DELAYS_MS[tries - 1]);
          return;
        }
        setMapsStatus(MAPS_FAILED);
      }
    };

    loadMaps(1);
    return () => {
      cancelled = true;
      clearTimeout(retryTimer);
    };
  }, [mapLoads]);

  const retryMapLoad = () => {
    setMapsStatus(MAPS_LOADING);
    setMapLoads(loads => loads + 1);
  };

  useEffect(() => {
    const loadItems = async () => {
      try {
        setItems(await getItems());
      } catch (error) {
        // All items and no items work without the list
        console.error('Error loading items:', error);
        setItemsFailed(true);
      }
    };

    loadItems();
  }, []);

  const handleCreateGame = async (e) => {
    e.preventDefault();
    if (!roomName || !playerName || !selectedMap) {
      setError('Please fill in all fields');
      return;
    }
    
    setIsLoading(true);
    setError('');
    
    try {
      const response = await createGame({
        playerName,
        roomName,
        mapType: selectedMap,
        roundsToWin,
        teams,
        ...requestSettings(advancedOptions, isMatch, items)
      });
      
      // Navigate to game page with game info as query parameters
      navigate(`/game?roomId=${response.roomId}&playerId=${response.playerId}&playerToken=${response.playerToken}&roomCode=${response.roomCode}&canvasSizeX=${response.canvasSizeX}&canvasSizeY=${response.canvasSizeY}`);
    } catch (error) {
      console.error('Error creating game:', error);
      setError(failureText(error));
      setIsLoading(false);
    }
  };

  const handleJoinGame = useCallback(async (e) => {
    e.preventDefault();
    if (!roomCode || !playerName || !roomPassword) {
      setError('Please fill in all fields');
      return;
    }
    
    setIsLoading(true);
    setError('');
    
    try {
      const response = await joinGame({
        playerName,
        roomCode,
        roomPassword,
        isSpectator
      });
      
      // Navigate to game page with game info as query parameters
      let url = `/game?roomId=${response.roomId}&playerId=${response.playerId}&playerToken=${response.playerToken}&roomCode=${response.roomCode}&isSpectator=${response.isSpectator}&canvasSizeX=${response.canvasSizeX}&canvasSizeY=${response.canvasSizeY}`;

      // Include training mode info if joining a training game
      if (response.trainingMode) {
        url += `&trainingMode=true&tickMultiplier=${response.tickMultiplier}`;
        if (response.maxGameDurationSec) url += `&maxGameDurationSec=${response.maxGameDurationSec}`;
        if (response.maxKills) url += `&maxKills=${response.maxKills}`;
      }

      navigate(url);
    } catch (error) {
      console.error('Error joining game:', error);
      setError(failureText(error));
      setIsLoading(false);
    }
  }, [navigate, playerName, roomCode, roomPassword, isSpectator]);

  return (
    <div className="landing-page">
      <div className="landing-header">
        <h1>Go Towerfall!</h1>
        <p>Create a new game room or join an existing one</p>
      </div>

      <div className="landing-content">
        <div className={previewedMap ? 'options-container options-aligned' : 'options-container'}>
          <div className="option-card">
            <h2>Create Game</h2>
            <p>Start a new game room that others can join</p>
            {activeOption !== 'create' && (
              <button 
                className="btn" 
                onClick={() => setActiveOption('create')}
              >
                Create New Game
              </button>
            )}
            
            {activeOption === 'create' && (
              <form className="form" onSubmit={handleCreateGame}>
                <div className="form-group">
                  <label htmlFor="create-room-name">Room Name</label>
                  <input
                    id="create-room-name"
                    type="text"
                    value={roomName}
                    onChange={(e) => setRoomName(e.target.value)}
                    placeholder="Enter room name"
                    maxLength={MAX_ROOM_NAME_LENGTH}
                    required
                    disabled={isLoading}
                  />
                </div>
                
                <div className="form-group">
                  <label htmlFor="create-player-name">Your Name</label>
                  <input
                    id="create-player-name"
                    type="text"
                    value={playerName}
                    onChange={(e) => setPlayerName(e.target.value)}
                    placeholder="Enter your name"
                    maxLength={MAX_PLAYER_NAME_LENGTH}
                    required
                    disabled={isLoading}
                  />
                </div>

                <div className="form-group">
                  <label htmlFor="map-select">Select Map</label>
                  <select
                    id="map-select"
                    value={selectedMap}
                    onChange={(e) => setSelectedMap(e.target.value)}
                    required
                    disabled={isLoading || mapsStatus !== MAPS_READY}
                  >
                    {mapsStatus === MAPS_LOADING && <option value="">Loading maps...</option>}
                    {maps.map(map => (
                      <option key={map.type} value={map.type}>
                        {map.name}
                      </option>
                    ))}
                  </select>
                  {mapsStatus === MAPS_FAILED && (
                    <div className="error map-load-error">
                      <span>Failed to load maps</span>
                      <button type="button" className="btn" onClick={retryMapLoad}>
                        Retry
                      </button>
                    </div>
                  )}
                  {mapRotation && <p className="hint">The map of the first round. Each later round is on another one</p>}
                </div>

                <div className="form-group">
                  <label htmlFor="rounds-select">First to</label>
                  <select
                    id="rounds-select"
                    value={roundsToWin}
                    onChange={(e) => setRoundsToWin(Number(e.target.value))}
                    disabled={isLoading}
                  >
                    {ROUNDS_TO_WIN_OPTIONS.map(({ value, label }) => (
                      <option key={value} value={value}>
                        {label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="form-group">
                  <label htmlFor="teams-select">Teams</label>
                  <select
                    id="teams-select"
                    value={teams ? TWO_TEAMS : EVERYONE_FOR_THEMSELVES}
                    onChange={(e) => setWantsTeams(e.target.value === TWO_TEAMS)}
                    disabled={isLoading || roundsToWin === 0}
                  >
                    <option value={EVERYONE_FOR_THEMSELVES}>Everyone for themselves</option>
                    <option value={TWO_TEAMS}>Two teams</option>
                  </select>
                </div>

                <div className="form-group">
                  <button
                    type="button"
                    className="btn"
                    onClick={() => setAdvancedDraft(advancedOptions)}
                    disabled={isLoading}
                    aria-describedby="advanced-summary"
                  >
                    Advanced options
                  </button>
                  <p id="advanced-summary" className="hint">{settingsSummary(advancedOptions, isMatch)}</p>
                  {/* The window says so itself while it is open */}
                  {withoutItems && !advancedOpen && <p className="hint">Pick at least one item, or choose "No items"</p>}
                </div>

                {advancedOpen && (
                  <AdvancedOptionsDialog
                    options={advancedDraft}
                    onChange={changeAdvancedDraft}
                    isMatch={isMatch}
                    items={items}
                    itemsFailed={itemsFailed}
                    disabled={isLoading}
                    onOk={applyAdvancedDraft}
                    onCancel={() => setAdvancedDraft(null)}
                  />
                )}
                
                {error && <div className="error">{error}</div>}
                
                <button type="submit" className="btn" disabled={isLoading || withoutItems}>
                  {isLoading ? 'Creating...' : 'Start Game'}
                </button>
              </form>
            )}
          </div>
          
          {/* The map's card goes under the one to join, and the column lines up with the card to create */}
          <div className="options-column">
            <div className="option-card">
              <h2>Join Game</h2>
              <p>Join an existing game room with a password</p>
              {activeOption !== 'join' && (
                <button 
                  className="btn" 
                  onClick={() => setActiveOption('join')}
                >
                  Join Existing Game
                </button>
              )}
              
              {activeOption === 'join' && (
                <form className="form" onSubmit={handleJoinGame}>
                  <div className="form-group">
                    <label htmlFor="join-room-code">Room Code</label>
                    <input
                      id="join-room-code"
                      type="text"
                      value={roomCode}
                      onChange={(e) => setRoomCode(e.target.value)}
                      placeholder="Enter room code"
                      required
                      disabled={isLoading}
                    />
                  </div>
                  
                  <div className="form-group">
                    <label htmlFor="room-password">Room Password</label>
                    <input
                      id="room-password"
                      type="text"
                      value={roomPassword}
                      onChange={(e) => setRoomPassword(e.target.value)}
                      placeholder="Enter room password"
                      required
                      disabled={isLoading}
                    />
                  </div>

                  
                  
                  <div className="form-group">
                    <label htmlFor="join-player-name">Your Name</label>
                    <input
                      id="join-player-name"
                      type="text"
                      value={playerName}
                      onChange={(e) => setPlayerName(e.target.value)}
                      placeholder="Enter your name"
                      maxLength={MAX_PLAYER_NAME_LENGTH}
                      required
                      disabled={isLoading}
                    />
                  </div>

                  <div className="form-group">
                    <label className="checkbox-label">
                      <input
                        type="checkbox"
                        checked={isSpectator}
                        onChange={(e) => setIsSpectator(e.target.checked)}
                        disabled={isLoading}
                      />
                      Join as spectator
                    </label>
                  </div>
                  
                  {error && <div className="error">{error}</div>}
                  
                  <button type="submit" className="btn" disabled={isLoading}>
                    {isLoading ? 'Joining...' : 'Join Game'}
                  </button>
                </form>
              )}
            </div>

            {previewedMap && (
              <div className="option-card map-card">
                <h2>Map Preview</h2>
                <MapPreview map={previewedMap} />
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default LandingPage;

import React, { useState, useCallback, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { getMaps, getItems, createGame, joinGame } from '../Api';
import ItemsDialog from '../components/ItemsDialog';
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

// Which items drop, offered when creating a game
const ALL_ITEMS = 'all';
const NO_ITEMS = 'none';
const SELECTED_ITEMS = 'selected';
// What the field shows once the window of items is closed. A select reports no
// change when its own value is picked again, so "Select items" must not be it
const CHOSEN_ITEMS = 'chosen';

// Seconds until the next item drops, from the start or from when the last one was taken
const ITEM_DROP_INTERVAL_OPTIONS = [
  { value: 2, label: 'Very fast (2 seconds)' },
  { value: 5, label: 'Fast (5 seconds)' },
  { value: 10, label: 'Normal (10 seconds)' },
  { value: 20, label: 'Slow (20 seconds)' },
  { value: 30, label: 'Very slow (30 seconds)' },
];
const PRESELECTED_ITEM_DROP_INTERVAL = 10;

// The server refuses a longer player name
const MAX_PLAYER_NAME_LENGTH = 64;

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
  const [roundsToWin, setRoundsToWin] = useState(PRESELECTED_ROUNDS_TO_WIN);
  // Whether the player wants a new map every round. Free play has no rounds, so no rotation
  const [wantsMapRotation, setWantsMapRotation] = useState(true);
  const [isSuddenDeathTicked, setIsSuddenDeathTicked] = useState(false);
  const [wantsTeams, setWantsTeams] = useState(false);
  const [itemChoice, setItemChoice] = useState(ALL_ITEMS);
  const [itemDropIntervalSec, setItemDropIntervalSec] = useState(PRESELECTED_ITEM_DROP_INTERVAL);
  const [items, setItems] = useState([]);
  const [itemsFailed, setItemsFailed] = useState(false);
  const [untickedKinds, setUntickedKinds] = useState([]);
  const [itemsDialogOpen, setItemsDialogOpen] = useState(false);

  // Free play has no rounds for the lava to end
  const suddenDeath = roundsToWin > 0 && isSuddenDeathTicked;
  // Free play has no rounds for a team to win
  const teams = roundsToWin > 0 && wantsTeams;
  const tickedKinds = items.map(item => item.kind).filter(kind => !untickedKinds.includes(kind));
  const noItemTicked = itemChoice === SELECTED_ITEMS && tickedKinds.length === 0;
  const mapRotation = wantsMapRotation && roundsToWin > 0;
  const previewedMap = activeOption === 'create' ? maps.find(map => map.type === selectedMap) : undefined;

  useEffect(() => {
    const loadMaps = async () => {
      try {
        const maps = await getMaps();
        setMaps(maps);
        if (maps.length > 0) {
          const preselected = maps.find(map => map.type === PRESELECTED_MAP_TYPE) || maps[0];
          setSelectedMap(preselected.type);
        }
      } catch (error) {
        console.error('Error loading maps:', error);
        setError('Failed to load maps');
      }
    };

    loadMaps();
  }, []);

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

  const chooseItems = (choice) => {
    setItemChoice(choice);
    setItemsDialogOpen(choice === SELECTED_ITEMS);
  };

  const toggleKind = (kind) => setUntickedKinds(unticked =>
    unticked.includes(kind) ? unticked.filter(other => other !== kind) : [...unticked, kind]);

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
        mapRotation,
        suddenDeath,
        teams,
        itemDrops: itemChoice !== NO_ITEMS,
        ...(itemChoice !== NO_ITEMS && { itemDropIntervalSec }),
        ...(itemChoice === SELECTED_ITEMS && { itemKinds: tickedKinds })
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
                    disabled={isLoading}
                  >
                    {maps.map(map => (
                      <option key={map.type} value={map.type}>
                        {map.name}
                      </option>
                    ))}
                  </select>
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
                  <label className="checkbox-label">
                    <input
                      type="checkbox"
                      checked={mapRotation}
                      onChange={(e) => setWantsMapRotation(e.target.checked)}
                      disabled={isLoading || roundsToWin === 0}
                    />
                    New map every round
                  </label>
                </div>

                <div className="form-group">
                  <label className="checkbox-label">
                    <input
                      type="checkbox"
                      checked={suddenDeath}
                      onChange={(e) => setIsSuddenDeathTicked(e.target.checked)}
                      disabled={isLoading || roundsToWin === 0}
                      aria-describedby="sudden-death-hint"
                    />
                    Sudden death
                  </label>
                  <p id="sudden-death-hint" className="hint">Lava rises after 40 seconds</p>
                </div>

                <div className="form-group">
                  <label htmlFor="items-select">Items</label>
                  <select
                    id="items-select"
                    value={itemChoice === SELECTED_ITEMS && !itemsDialogOpen ? CHOSEN_ITEMS : itemChoice}
                    onChange={(e) => chooseItems(e.target.value)}
                    disabled={isLoading}
                  >
                    <option value={ALL_ITEMS}>All items</option>
                    <option value={NO_ITEMS}>No items</option>
                    <option value={SELECTED_ITEMS} disabled={items.length === 0}>Select items</option>
                    {itemChoice === SELECTED_ITEMS && (
                      <option value={CHOSEN_ITEMS} hidden>
                        Selected items ({tickedKinds.length} of {items.length})
                      </option>
                    )}
                  </select>
                  {itemsFailed && <p className="hint">The list of items could not be loaded, so you cannot select from it</p>}
                  {noItemTicked && <p className="hint">Pick at least one item, or choose "No items"</p>}
                </div>

                <div className="form-group">
                  <label htmlFor="item-drop-rate-select">Item Drop Rate</label>
                  <select
                    id="item-drop-rate-select"
                    value={itemDropIntervalSec}
                    onChange={(e) => setItemDropIntervalSec(Number(e.target.value))}
                    disabled={isLoading || itemChoice === NO_ITEMS}
                  >
                    {ITEM_DROP_INTERVAL_OPTIONS.map(({ value, label }) => (
                      <option key={value} value={value}>
                        {label}
                      </option>
                    ))}
                  </select>
                </div>

                {itemsDialogOpen && (
                  <ItemsDialog
                    items={items}
                    enabledKinds={tickedKinds}
                    onToggle={toggleKind}
                    onClose={() => setItemsDialogOpen(false)}
                  />
                )}
                
                {error && <div className="error">{error}</div>}
                
                <button type="submit" className="btn" disabled={isLoading || noItemTicked}>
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

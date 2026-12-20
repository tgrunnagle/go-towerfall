import React, { useState } from 'react';
import AdvancedOptionsDialog, {
  ALL_ITEMS, DEFAULT_OPTIONS, MAX_ROOM_NAME_LENGTH, NO_ITEMS, SELECTED_ITEMS, noItemTicked, requestSettings,
} from './AdvancedOptionsDialog';
import { changeSettings } from '../Api';

// The most round wins a match can ask for (MaxRoundsToWin in backend/pkg/server/match.go)
const MAX_ROUNDS_TO_WIN = 10;
// "First to" offers free play, as on the create form, and 1 to MAX_ROUNDS_TO_WIN rounds
const ROUNDS_TO_WIN_OPTIONS = [
  { value: 0, label: 'Free play (no rounds)' },
  ...Array.from({ length: MAX_ROUNDS_TO_WIN }, (_, i) => ({ value: i + 1, label: i === 0 ? '1 round' : `${i + 1} rounds` })),
];

// The choices of "Teams", as on the create form
const EVERYONE_FOR_THEMSELVES = 'solo';
const TWO_TEAMS = 'teams';

// The phases of a match room in which a change of settings is in effect at once; in the others it
// waits for the next round (changeSettings in backend/pkg/server/settings.go)
const AT_ONCE = ['waiting', 'paused'];

// The choices of the window for a room's settings, as a full update carries them. The room's
// wait of 0 is the default one, which the window shows as Normal. The map is no setting: the
// window keeps the current one ('') until the game master picks one, unless one waits
export function settingsOptions(settings, items) {
  const itemKinds = settings.itemKinds;
  return {
    roomName: settings.roomName ?? '',
    mapType: settings.mapType ?? '',
    roundsToWin: settings.roundsToWin ?? 0,
    teams: Boolean(settings.teams),
    mapRotation: Boolean(settings.mapRotation),
    suddenDeath: Boolean(settings.suddenDeath),
    itemChoice: !settings.itemDrops ? NO_ITEMS : itemKinds ? SELECTED_ITEMS : ALL_ITEMS,
    itemDropIntervalSec: settings.itemDropIntervalSec || DEFAULT_OPTIONS.itemDropIntervalSec,
    untickedKinds: itemKinds ? items.map(item => item.kind).filter(kind => !itemKinds.includes(kind)) : [],
    disabledFeatures: settings.disabledFeatures ?? [],
  };
}

// The settings to send for the choices, for a room with the settings given: the whole settings,
// so that unchanged choices send the room's own back. Without a name the room keeps its own. The
// choices say whether the room plays matches: free play sends none of the settings of a match, and
// so ends the room's teams; only a match has teams
export function optionsSettings(options, settings, items) {
  const isMatch = options.roundsToWin > 0;
  const body = {
    ...(options.roomName && { roomName: options.roomName }),
    ...(options.mapType && { mapType: options.mapType }),
    ...(isMatch && { roundsToWin: options.roundsToWin }),
    ...(isMatch && options.teams && { teams: true }),
    ...requestSettings(options, isMatch, items),
  };
  if (body.itemDrops && settings.itemDrops && !settings.itemDropIntervalSec
    && options.itemDropIntervalSec === DEFAULT_OPTIONS.itemDropIntervalSec) {
    body.itemDropIntervalSec = settings.itemDropIntervalSec ?? 0;
  }
  // Without the list of items the kinds cannot be ticked, so they stay as they are
  if (options.itemChoice === SELECTED_ITEMS && items.length === 0) body.itemKinds = settings.itemKinds;
  return body;
}

// Whether the choices ask for the settings the room has, so that OK has nothing to send
export const unchangedSettings = (options, settings, items) =>
  JSON.stringify(optionsSettings(options, settings, items))
    === JSON.stringify(optionsSettings(settingsOptions(settings, items), settings, items));

// Whether a change of settings saved now waits for the next round: during the rounds of a match,
// from a countdown to the end of the wait of match_over. The room's name changes at once
export const changeWaits = ({ settings, phase }) => settings.roundsToWin > 0 && phase !== null && !AT_ONCE.includes(phase);

// The window of advanced options on the game page, with the name and the settings of the room:
// everyone sees them, and the game master changes them. It opens on the settings that wait for the
// next round, if any wait, and else on those in effect, and follows them until the game master
// changes a choice. OK sends the draft, if it changed anything, and closes the window once the
// server accepts it; a refusal keeps the window open with the reason and the draft. Cancel and
// Escape drop the draft. Anyone but the game master has a Close button instead. During a pause it
// has a Resume button, which drops the draft and resumes
const RoomSettingsDialog = ({
  roomId, playerToken, settings, pendingSettings, phase, isGameMaster, items, itemsFailed, maps, onResume, onClose,
}) => {
  // The choices the game master has changed and not sent, null while there are none
  const [draft, setDraft] = useState(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  // The settings the window opens on, and to which OK compares the draft: sending the settings in
  // effect while others wait is a change, as it cancels them
  const shown = pendingSettings ?? settings;
  const options = draft ?? settingsOptions(shown, items);
  // Which fields are enabled follows the mode of the draft, not the room's
  const isMatch = options.roundsToWin > 0;
  const lockReason = isGameMaster ? null : 'Only the game master can change the settings';
  const canEdit = isGameMaster && !saving;
  // A server that predates roomName sends none, and then the window sends none either. A name of
  // spaces only is no name, as the server says
  const nameMissing = Boolean(settings.roomName) && !options.roomName.trim();

  const change = (patch) => {
    setDraft({ ...options, ...patch });
    setError('');
  };

  const ok = async () => {
    if (unchangedSettings(options, shown, items)) {
      onClose();
      return;
    }
    setSaving(true);
    setError('');
    try {
      const response = await changeSettings(roomId, playerToken, optionsSettings(options, shown, items));
      if (response.success) {
        onClose();
        return;
      }
      setError(response.error || 'The settings could not be saved');
    } catch (failure) {
      const reason = failure.response?.data?.error;
      setError(typeof reason === 'string' && reason ? reason : 'The settings could not be saved');
    }
    setSaving(false);
  };

  const nameField = (
    <div className="form-group">
      <label htmlFor="room-name-input">Room Name</label>
      <input
        id="room-name-input"
        type="text"
        value={options.roomName}
        onChange={(e) => change({ roomName: e.target.value })}
        maxLength={MAX_ROOM_NAME_LENGTH}
        disabled={!canEdit}
        aria-describedby={nameMissing ? 'room-name-hint' : undefined}
      />
      {nameMissing && <p id="room-name-hint" className="hint">The room needs a name</p>}
    </div>
  );

  // A new map is a one-off choice: in free play, in waiting and paused the room starts over on it at
  // once, and during the rounds of a match the next round is on it
  const mapField = (
    <div className="form-group">
      <label htmlFor="room-map-select">Map</label>
      <select
        id="room-map-select"
        value={options.mapType}
        onChange={(e) => change({ mapType: e.target.value })}
        disabled={!canEdit}
      >
        <option value="">Keep current map</option>
        {maps.map(map => (
          <option key={map.type} value={map.type}>{map.name}</option>
        ))}
      </select>
    </div>
  );

  const firstTo = (
    <div className="form-group">
      <label htmlFor="room-rounds-select">First to</label>
      <select
        id="room-rounds-select"
        value={options.roundsToWin}
        onChange={(e) => change({ roundsToWin: Number(e.target.value) })}
        disabled={!canEdit}
      >
        {ROUNDS_TO_WIN_OPTIONS.map(({ value, label }) => (
          <option key={value} value={value}>{label}</option>
        ))}
      </select>
    </div>
  );

  // Two teams or everyone for themselves, as on the create form. Free play has no teams, so there it
  // shows everyone for themselves and is disabled, and the choice comes back with the rounds. A
  // change starts a new match: at once in waiting and paused, else at the next round
  const teamsField = (
    <div className="form-group">
      <label htmlFor="room-teams-select">Teams</label>
      <select
        id="room-teams-select"
        value={isMatch && options.teams ? TWO_TEAMS : EVERYONE_FOR_THEMSELVES}
        onChange={(e) => change({ teams: e.target.value === TWO_TEAMS })}
        disabled={!canEdit || !isMatch}
      >
        <option value={EVERYONE_FOR_THEMSELVES}>Everyone for themselves</option>
        <option value={TWO_TEAMS}>Two teams</option>
      </select>
    </div>
  );

  return (
    <AdvancedOptionsDialog
      options={options}
      onChange={change}
      isMatch={isMatch}
      items={items}
      itemsFailed={itemsFailed}
      disabled={!canEdit}
      onOk={isGameMaster ? ok : undefined}
      okDisabled={saving || nameMissing || noItemTicked(options, items)}
      okLabel={saving ? 'Saving...' : 'OK'}
      onCancel={onClose}
      before={<>{nameField}{mapField}{firstTo}{teamsField}</>}
      actions={isGameMaster && phase === 'paused' && (
        <button type="button" className="btn" onClick={onResume}>
          Resume
        </button>
      )}
    >
      {lockReason && <p className="hint">{lockReason}</p>}
      {pendingSettings && <p className="hint">These settings wait for the next round</p>}
      {isGameMaster && changeWaits({ settings, phase }) && (
        <p className="hint">A change applies next round; the room name changes at once</p>
      )}
      {error && <p className="error">{error}</p>}
    </AdvancedOptionsDialog>
  );
};

export default RoomSettingsDialog;

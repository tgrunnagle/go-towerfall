import React, { useState } from 'react';
import AdvancedOptionsDialog, {
  ALL_ITEMS, DEFAULT_OPTIONS, MAX_ROOM_NAME_LENGTH, NO_ITEMS, SELECTED_ITEMS, noItemTicked, requestSettings,
} from './AdvancedOptionsDialog';
import { changeSettings } from '../Api';

// The most round wins a match can ask for (MaxRoundsToWin in backend/pkg/server/match.go)
const MAX_ROUNDS_TO_WIN = 10;
const ROUNDS_TO_WIN_OPTIONS = Array.from({ length: MAX_ROUNDS_TO_WIN }, (_, i) => i + 1);

// The phases of a match room in which the game master may change the settings, and those in
// which it may change roundsToWin too (changeSettings in backend/pkg/server/settings.go)
const BETWEEN_ROUNDS = ['waiting', 'round_over', 'match_over', 'paused'];
const BETWEEN_MATCHES = ['waiting', 'match_over', 'paused'];

// The choices of the window for a room's settings, as a full update carries them. The room's
// wait of 0 is the default one, which the window shows as Normal
export function settingsOptions(settings, items) {
  const itemKinds = settings.itemKinds;
  return {
    roomName: settings.roomName ?? '',
    roundsToWin: settings.roundsToWin ?? 0,
    mapRotation: Boolean(settings.mapRotation),
    suddenDeath: Boolean(settings.suddenDeath),
    itemChoice: !settings.itemDrops ? NO_ITEMS : itemKinds ? SELECTED_ITEMS : ALL_ITEMS,
    itemDropIntervalSec: settings.itemDropIntervalSec || DEFAULT_OPTIONS.itemDropIntervalSec,
    untickedKinds: itemKinds ? items.map(item => item.kind).filter(kind => !itemKinds.includes(kind)) : [],
    disabledFeatures: settings.disabledFeatures ?? [],
  };
}

// The settings to send for the choices, for a room with the settings given: the whole settings,
// so that unchanged choices send the room's own back. Without a name the room keeps its own
export function optionsSettings(options, settings, items) {
  const isMatch = settings.roundsToWin > 0;
  const body = {
    ...(options.roomName && { roomName: options.roomName }),
    ...(isMatch && { roundsToWin: options.roundsToWin }),
    ...(settings.teams && { teams: true }),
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

// Why the player cannot change the settings other than the room's name now, or null if it can.
// The game master can rename the room at any time
export function settingsLockReason({ settings, phase, isGameMaster }) {
  if (!isGameMaster) return 'Only the game master can change the settings';
  if (settings.roundsToWin > 0 && !BETWEEN_ROUNDS.includes(phase)) return 'The settings can be changed between rounds';
  return null;
}

// The window of advanced options on the game page, with the name and the settings of the room:
// everyone sees them, and the game master changes them while it may. It follows the room's
// settings until the game master changes a choice. OK sends the draft, if it changed anything, and
// closes the window once the server accepts it; a refusal keeps the window open with the reason
// and the draft. Cancel and Escape drop the draft. Anyone but the game master has a Close button
// instead. During a pause it has a Resume button, which drops the draft and resumes
const RoomSettingsDialog = ({ roomId, playerToken, settings, phase, isGameMaster, items, itemsFailed, onResume, onClose }) => {
  // The choices the game master has changed and not sent, null while there are none
  const [draft, setDraft] = useState(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const options = draft ?? settingsOptions(settings, items);
  const isMatch = settings.roundsToWin > 0;
  const lockReason = settingsLockReason({ settings, phase, isGameMaster });
  const canEdit = lockReason === null && !saving;
  const canRename = isGameMaster && !saving;
  const roundsLocked = isMatch && !BETWEEN_MATCHES.includes(phase);
  // A server that predates roomName sends none, and then the window sends none either. A name of
  // spaces only is no name, as the server says
  const nameMissing = Boolean(settings.roomName) && !options.roomName.trim();

  const change = (patch) => {
    setDraft({ ...options, ...patch });
    setError('');
  };

  const ok = async () => {
    if (unchangedSettings(options, settings, items)) {
      onClose();
      return;
    }
    setSaving(true);
    setError('');
    try {
      const response = await changeSettings(roomId, playerToken, optionsSettings(options, settings, items));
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
        disabled={!canRename}
        aria-describedby={nameMissing ? 'room-name-hint' : undefined}
      />
      {nameMissing && <p id="room-name-hint" className="hint">The room needs a name</p>}
    </div>
  );

  const firstTo = isMatch && (
    <div className="form-group">
      <label htmlFor="room-rounds-select">First to</label>
      <select
        id="room-rounds-select"
        value={options.roundsToWin}
        onChange={(e) => change({ roundsToWin: Number(e.target.value) })}
        disabled={!canEdit || roundsLocked}
        aria-describedby={canEdit && roundsLocked ? 'room-rounds-hint' : undefined}
      >
        {ROUNDS_TO_WIN_OPTIONS.map(value => (
          <option key={value} value={value}>{value === 1 ? '1 round' : `${value} rounds`}</option>
        ))}
      </select>
      {canEdit && roundsLocked && <p id="room-rounds-hint" className="hint">First to can be changed between matches</p>}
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
      before={<>{nameField}{firstTo}</>}
      actions={isGameMaster && phase === 'paused' && (
        <button type="button" className="btn" onClick={onResume}>
          Resume
        </button>
      )}
    >
      {lockReason && <p className="hint">{lockReason}</p>}
      {error && <p className="error">{error}</p>}
    </AdvancedOptionsDialog>
  );
};

export default RoomSettingsDialog;

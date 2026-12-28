import React, { useEffect, useRef, useState } from 'react';
import ItemsDialog from './ItemsDialog';
import './FramedDialog.css';
import './AdvancedOptionsDialog.css';

// The server refuses a longer room name (MaxRoomNameLength in backend/pkg/server/settings.go)
export const MAX_ROOM_NAME_LENGTH = 64;

// Which items drop
export const ALL_ITEMS = 'all';
export const NO_ITEMS = 'none';
export const SELECTED_ITEMS = 'selected';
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

// The optional features a room can turn off, by the names of the server's disabledFeatures,
// in the order the window lists them. matchOnly ones exist only in a game with rounds
export const OPTIONAL_FEATURES = [
  { name: 'comeback_shields', label: 'Comeback shields', hint: 'Who is behind in wins starts a round with a shield', matchOnly: true },
  { name: 'item_vote', label: 'Item vote', hint: 'The dead vote on the next item', matchOnly: true },
  { name: 'awards', label: 'Awards', hint: 'Titles at the end of a match', matchOnly: true },
  { name: 'jump_pads', label: 'Jump pads', matchOnly: false },
  { name: 'spikes', label: 'Spikes', matchOnly: false },
  { name: 'crumbling_platforms', label: 'Crumbling platforms', matchOnly: false },
];

// The choices of the window as they are at first
export const DEFAULT_OPTIONS = {
  // Whether the player wants a new map every round. Free play has no rounds, so no rotation
  mapRotation: true,
  suddenDeath: false,
  itemChoice: ALL_ITEMS,
  itemDropIntervalSec: 10,
  // The kinds of items turned off in the window of items
  untickedKinds: [],
  // The names of the optional features that are off
  disabledFeatures: [],
};

// Whether a choice applies: in free play no setting of a match does, and without items
// the item drop rate does not
const applies = (key, { isMatch, options }) => {
  if (key === 'mapRotation' || key === 'suddenDeath') return isMatch;
  if (key === 'itemDropIntervalSec') return options.itemChoice !== NO_ITEMS;
  return true;
};

// The optional features that are off and apply: in free play none of a match's. The line under
// the button counts them and the request sends them, so both read them here
const appliedDisabledFeatures = (options, isMatch) => options.disabledFeatures
  .filter(name => isMatch || !OPTIONAL_FEATURES.find(feature => feature.name === name)?.matchOnly);

// How many settings differ from their defaults, of those that apply
export function changedSettings(options, isMatch) {
  const context = { isMatch, options };
  const changed = ['mapRotation', 'suddenDeath', 'itemChoice', 'itemDropIntervalSec']
    .filter(key => applies(key, context) && options[key] !== DEFAULT_OPTIONS[key]).length;
  return changed + appliedDisabledFeatures(options, isMatch).length;
}

// What the line under the button to open the window says
export const settingsSummary = (options, isMatch) => {
  const changed = changedSettings(options, isMatch);
  if (changed === 0) return 'Default settings';
  return changed === 1 ? '1 setting changed' : `${changed} settings changed`;
};

// The settings of a request to create a game, from the choices and the kinds of items there
// are. In free play no setting of a match is sent, and with every optional feature on there is
// no disabledFeatures
export function requestSettings(options, isMatch, items) {
  const { itemChoice } = options;
  const tickedKinds = items.map(item => item.kind).filter(kind => !options.untickedKinds.includes(kind));
  const disabledFeatures = appliedDisabledFeatures(options, isMatch).sort();
  return {
    mapRotation: isMatch && options.mapRotation,
    suddenDeath: isMatch && options.suddenDeath,
    itemDrops: itemChoice !== NO_ITEMS,
    ...(itemChoice !== NO_ITEMS && { itemDropIntervalSec: options.itemDropIntervalSec }),
    ...(itemChoice === SELECTED_ITEMS && { itemKinds: tickedKinds }),
    ...(disabledFeatures.length > 0 && { disabledFeatures }),
  };
}

// Whether "Select items" is chosen with every item off, which no game can start with
export const noItemTicked = (options, items) => options.itemChoice === SELECTED_ITEMS
  && items.every(item => options.untickedKinds.includes(item.kind));

// A window over the page with the settings of a game other than its map and rounds: map
// rotation, sudden death, items and the optional features. It is open for as long as it is
// rendered. options are the choices of its draft, and onChange(patch) changes some of them; the
// page that shows it keeps the draft apart from the choices in effect. OK calls onOk, which
// applies the draft, and Cancel and Escape call onCancel, which drops it; okDisabled disables OK.
// Without onOk the window is read only, and has one Close button, which calls onCancel. isMatch
// says whether the game has rounds: without them the settings of a match are disabled, unticked
// and keep their choice for when rounds come back. The game page puts more fields above the
// settings (before), notes below them (children) and more buttons before OK (actions)
const AdvancedOptionsDialog = ({
  options, onChange, isMatch, items, itemsFailed, disabled = false, onOk, okDisabled = false, okLabel = 'OK', onCancel,
  before, children, actions,
}) => {
  const dialogRef = useRef(null);
  const [itemsDialogOpen, setItemsDialogOpen] = useState(false);
  const { itemChoice, itemDropIntervalSec, untickedKinds, disabledFeatures } = options;
  const tickedKinds = items.map(item => item.kind).filter(kind => !untickedKinds.includes(kind));

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog.open) dialog.showModal();
  }, []);

  const chooseItems = (choice) => {
    onChange({ itemChoice: choice });
    setItemsDialogOpen(choice === SELECTED_ITEMS);
  };

  const toggleKind = (kind) => onChange({
    untickedKinds: untickedKinds.includes(kind) ? untickedKinds.filter(other => other !== kind) : [...untickedKinds, kind],
  });

  const toggleFeature = (name, on) => onChange({
    disabledFeatures: on ? disabledFeatures.filter(other => other !== name) : [...disabledFeatures, name],
  });

  return (
    // React passes on the close of the window of items inside this one as if it were its own
    <dialog ref={dialogRef} className="framed-dialog advanced-dialog" aria-labelledby="advanced-dialog-title" onClose={(e) => e.target === e.currentTarget && onCancel()}>
      <div className="advanced-dialog-header">
        <h2 id="advanced-dialog-title">Advanced options</h2>
      </div>

      {before}

      <div className="form-group">
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={isMatch && options.mapRotation}
            onChange={(e) => onChange({ mapRotation: e.target.checked })}
            disabled={disabled || !isMatch}
          />
          New map every round
        </label>
      </div>

      <div className="form-group">
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={isMatch && options.suddenDeath}
            onChange={(e) => onChange({ suddenDeath: e.target.checked })}
            disabled={disabled || !isMatch}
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
          disabled={disabled}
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
        {noItemTicked(options, items) && <p className="hint">Pick at least one item, or choose "No items"</p>}
      </div>

      <div className="form-group">
        <label htmlFor="item-drop-rate-select">Item Drop Rate</label>
        <select
          id="item-drop-rate-select"
          value={itemDropIntervalSec}
          onChange={(e) => onChange({ itemDropIntervalSec: Number(e.target.value) })}
          disabled={disabled || itemChoice === NO_ITEMS}
        >
          {ITEM_DROP_INTERVAL_OPTIONS.map(({ value, label }) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </div>

      <fieldset className="form-group advanced-features">
        <legend>Features</legend>
        {!isMatch && <p className="hint">Comeback shields, the item vote and awards are part of a game with rounds</p>}
        {OPTIONAL_FEATURES.map(({ name, label, hint, matchOnly }) => {
          const offered = isMatch || !matchOnly;
          return (
            <div key={name} className="advanced-feature">
              <label className="checkbox-label">
                <input
                  type="checkbox"
                  checked={offered && !disabledFeatures.includes(name)}
                  onChange={(e) => toggleFeature(name, e.target.checked)}
                  disabled={disabled || !offered}
                  aria-describedby={hint ? `${name}-hint` : undefined}
                />
                {label}
              </label>
              {hint && <p id={`${name}-hint`} className="hint">{hint}</p>}
            </div>
          );
        })}
      </fieldset>

      {children}

      <div className="advanced-dialog-actions">
        {actions}
        {onOk ? (
          <>
            <button type="button" className="btn" onClick={onOk} disabled={okDisabled}>
              {okLabel}
            </button>
            <button type="button" className="btn" onClick={onCancel}>
              Cancel
            </button>
          </>
        ) : (
          <button type="button" className="btn" onClick={onCancel}>
            Close
          </button>
        )}
      </div>

      {itemsDialogOpen && (
        <ItemsDialog
          items={items}
          enabledKinds={tickedKinds}
          onToggle={toggleKind}
          onClose={() => setItemsDialogOpen(false)}
        />
      )}
    </dialog>
  );
};

export default AdvancedOptionsDialog;

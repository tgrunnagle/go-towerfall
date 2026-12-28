import React, { useEffect, useRef, useState } from 'react';
import BotsPanel, { useBots } from './BotsPanel';
import TeamsPanel from './TeamsPanel';
import './FramedDialog.css';
import './BotsTeamsDialog.css';

// What the button and the window are called, by what the window has
const titleOf = (hasBots, hasTeams) => {
  if (hasBots && hasTeams) return 'Bots and teams';
  return hasTeams ? 'Teams' : 'Bots';
};

// The window itself, which is open for as long as it is rendered. Close and Escape call onClose.
// It takes the focus itself: the browser would give it to the first control, where the keys of the
// game would change the difficulty, or Enter remove a bot
const Window = ({ title, onClose, children }) => {
  const dialogRef = useRef(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog.open) dialog.showModal();
    dialog.focus();
  }, []);

  return (
    <dialog ref={dialogRef} tabIndex={-1} className="framed-dialog bots-teams-dialog" aria-labelledby="bots-teams-dialog-title" onClose={onClose}>
      <h2 id="bots-teams-dialog-title">{title}</h2>
      {children}
      <div className="bots-teams-actions">
        <button type="button" className="btn" onClick={onClose}>
          Close
        </button>
      </div>
    </dialog>
  );
};

// The button on the game page that opens the window of the room's bots and teams, and that
// window. The bots are left out while their list cannot be had, as without the Bot Service, and
// for others than the game master while there is no bot; the teams in a room without teams
// (teams is null). With neither there is no button, and an open window closes
const BotsTeamsDialog = ({ roomId, playerToken, isGameMaster, teams }) => {
  const [open, setOpen] = useState(false);
  const buttonRef = useRef(null);
  // Here and not in the window, as whether there is a button depends on the list
  const bots = useBots(roomId, playerToken);
  const hasBots = bots.list !== null && (isGameMaster || bots.list.length > 0);
  const hasTeams = Boolean(teams);
  const isEmpty = !hasBots && !hasTeams;

  useEffect(() => {
    if (isEmpty) setOpen(false);
  }, [isEmpty]);

  // The browser gives the focus back to the button when Escape closes the window, and Space,
  // which dashes, would press it
  const close = () => {
    setOpen(false);
    buttonRef.current?.blur();
  };

  if (isEmpty) return null;
  const title = titleOf(hasBots, hasTeams);

  return (
    <>
      <button ref={buttonRef} type="button" className="btn" onClick={() => setOpen(true)}>
        {title}
      </button>
      {open && (
        <Window title={title} onClose={close}>
          {hasBots && <BotsPanel bots={bots} isGameMaster={isGameMaster} />}
          {hasTeams && (
            <TeamsPanel roomId={roomId} playerToken={playerToken} teams={teams} isGameMaster={isGameMaster} />
          )}
        </Window>
      )}
    </>
  );
};

export default BotsTeamsDialog;

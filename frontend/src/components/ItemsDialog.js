import React, { useEffect, useRef } from 'react';
import './ItemsDialog.css';

// The item as the game draws it
const ItemIcon = ({ kind }) => {
  const canvasRef = useRef(null);

  useEffect(() => {
    // From GameModule.js, which index.html loads before React
    window.drawItemIcon?.(canvasRef.current, kind);
  }, [kind]);

  return <canvas ref={canvasRef} className="item-icon" aria-hidden="true" />;
};

// A window over the page with a card per item, which a click turns on or off.
// It is open for as long as it is rendered, and calls onClose for its X and for Escape
const ItemsDialog = ({ items, enabledKinds, onToggle, onClose }) => {
  const dialogRef = useRef(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog.open) dialog.showModal();
  }, []);

  return (
    <dialog ref={dialogRef} className="items-dialog" aria-labelledby="items-dialog-title" onClose={onClose}>
      <div className="items-dialog-header">
        <h2 id="items-dialog-title">Items</h2>
        <button type="button" className="items-dialog-close" aria-label="Close" onClick={onClose}>
          X
        </button>
      </div>
      <p className="hint">Click an item to turn it on or off</p>
      <div className="items-grid" role="group" aria-label="Items that drop">
        {items.map(({ kind, name, description }) => (
          <button
            key={kind}
            type="button"
            className="item-card"
            aria-pressed={enabledKinds.includes(kind)}
            onClick={() => onToggle(kind)}
          >
            <ItemIcon kind={kind} />
            <span className="item-name">{name}</span>
            <span className="item-description">{description}</span>
          </button>
        ))}
      </div>
      {enabledKinds.length === 0 && <p className="hint">Pick at least one item, or choose "No items"</p>}
    </dialog>
  );
};

export default ItemsDialog;

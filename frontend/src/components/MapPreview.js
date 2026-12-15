import React, { useEffect, useRef } from 'react';

// A whole room of a map, as the game draws it
const MapPreview = ({ map }) => {
  const canvasRef = useRef(null);
  const { name, theme, layout } = map;

  useEffect(() => {
    // From GameModule.js, which index.html loads before React
    window.drawMapPreview?.(canvasRef.current, { theme, layout });
  }, [theme, layout]);

  return (
    <figure className="map-preview">
      <canvas ref={canvasRef} className="map-preview-canvas" role="img" aria-label={`Map ${name}`} />
      <figcaption>{name}</figcaption>
    </figure>
  );
};

export default MapPreview;

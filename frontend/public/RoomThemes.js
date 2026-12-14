// The art a room can be drawn with, named by `theme` in the files of the server's
// maps (backend/pkg/server/game_maps/meta/). scripts/generate-room-art.js draws
// each theme's backdrop and its row of tiles, in this order.
export const ROOM_THEMES = {
    meadow: { backdropColor: '#dcedf7' },
    desert: { backdropColor: '#fbe9c8' },
    castle: { backdropColor: '#d9d5e3' },
    sky: { backdropColor: '#f5dfeb' },
    cavern: { backdropColor: '#c9dede' },
    frost: { backdropColor: '#dfe9f8' },
};

export const DEFAULT_THEME = 'meadow';

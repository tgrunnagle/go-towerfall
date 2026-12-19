// The art a room can be drawn with, named by `theme` in the files of the server's
// maps (backend/pkg/server/game_maps/meta/). scripts/generate-room-art.js draws
// each theme's backdrop and its row of tiles, in this order.
//
// A theme may also set how its crumbling platforms are drawn: crumbleCracks false leaves out
// the cracks drawn over their tiles, and crumbleOutlineColor is the colour of the outline left
// where one was while it is gone (Constants.CRUMBLE_OUTLINE_COLOR if not set).
export const ROOM_THEMES = {
    meadow: { backdropColor: '#dcedf7' },
    desert: { backdropColor: '#fbe9c8' },
    castle: { backdropColor: '#d9d5e3' },
    sky: { backdropColor: '#f5dfeb' },
    cavern: { backdropColor: '#c9dede' },
    frost: { backdropColor: '#dfe9f8' },
    // Its crumbling platforms are clouds, which need no cracks to look soft, on a pale sky
    cloud: { backdropColor: '#cfe6fa', crumbleCracks: false, crumbleOutlineColor: 'rgba(70, 110, 170, 0.45)' },
};

export const DEFAULT_THEME = 'meadow';

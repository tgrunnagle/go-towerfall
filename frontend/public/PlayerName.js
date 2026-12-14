import { Constants } from './Constants.js';

// A player's name as the overlays show it. Cut by character, not by UTF-16 unit, which
// could split an emoji
export const shortenName = (name) => Array.from(name).slice(0, Constants.OVERLAY_NAME_LENGTH).join('');

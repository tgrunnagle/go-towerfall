import { Constants } from './Constants.js';

// Draws a hint of one line in a box, centred at centerX with its bottom at bottom. Returns where
// its top is
export function drawHint(canvasCtx, text, centerX, bottom) {
    canvasCtx.save();
    canvasCtx.font = Constants.HINT_FONT;
    const padding = Constants.MATCH_SCORE_PADDING_PX;
    const width = canvasCtx.measureText(text).width + 2 * padding;
    const height = Constants.MATCH_SCORE_LINE_HEIGHT_PX + 2 * padding;
    canvasCtx.fillStyle = Constants.MATCH_SCORE_BG_COLOR;
    canvasCtx.fillRect(centerX - width / 2, bottom - height, width, height);
    canvasCtx.fillStyle = Constants.MATCH_STATUS_COLOR;
    canvasCtx.textAlign = 'center';
    canvasCtx.textBaseline = 'middle';
    canvasCtx.fillText(text, centerX, bottom - height / 2);
    canvasCtx.restore();
    return bottom - height;
}

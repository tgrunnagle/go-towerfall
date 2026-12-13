import { GameObjectWithPosition } from "./GameObject.js";

export class BlockGameObject extends GameObjectWithPosition {
    // Blocks keep the base class's empty render(): BlockLayer draws them all,
    // behind every other object, and uses this for those it cannot draw as tiles
    drawFlat(canvasCtx) {
        if (!this.serverState.pts || this.serverState.pts.length < 2) {
            return;
        }
        canvasCtx.fillStyle = '#009900';
        canvasCtx.beginPath();
        canvasCtx.moveTo(this.serverState.pts[0].X, this.serverState.pts[0].Y);
        for (let i = 1; i < this.serverState.pts.length; i++) {
            canvasCtx.lineTo(this.serverState.pts[i].X, this.serverState.pts[i].Y);
        }
        canvasCtx.closePath();
        canvasCtx.fill();
    }
}
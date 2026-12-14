import { GameObject } from './GameObject.js';
import { Constants } from '../Constants.js';
import { itemKind } from '../ItemKinds.js';
import { ART_SCALE, FRAMES, sprites } from '../Sprites.js';

// An item that lies in the arena until a player touches it
export class ItemGameObject extends GameObject {
    // Bobs up and down around its place on the server, which does not move
    render(canvasCtx, timestamp) {
        const { x, y: restY, rad, kind } = this.serverState;
        const { itemFrame, itemCentreY, drawPlain } = itemKind(kind);
        const y = restY + Constants.ITEM_BOB_PX * Math.sin(2 * Math.PI * Constants.ITEM_BOB_HZ * timestamp / 1000);
        if (itemFrame && sprites.isLoaded('items')) {
            sprites.draw(canvasCtx, itemFrame, x - FRAMES[itemFrame].w * ART_SCALE / 2, y - itemCentreY * ART_SCALE);
        } else {
            drawPlain(canvasCtx, x, y, rad);
        }
    }
}

import { BufferImageSource, Texture } from '~/rendering';
import { Sprite } from '~/scene';

import type { TestScene } from '../../types';
import type { Renderer } from '~/rendering';
import type { Container } from '~/scene';

// straight red, green, blue and white texels at alpha 128, 192, 64 and 128
const texels = [255, 0, 0, 128, 0, 255, 0, 192, 0, 0, 255, 64, 255, 255, 255, 128];

export const scene: TestScene = {
    it: 'should premultiply translucent buffer textures on upload, the same on WebGL and WebGPU',
    renderers: ['webgl2', 'webgpu'],
    create: async (scene: Container, renderer: Renderer) =>
    {
        const bytes = new BufferImageSource({
            resource: new Uint8Array(texels), width: 2, height: 2, format: 'rgba8unorm', scaleMode: 'nearest',
        });
        // the same colours as halves, at alpha 0.5, 0.75, 0.25 and 0.5
        const halves = new BufferImageSource({
            resource: new Uint16Array([
                0x3c00, 0, 0, 0x3800,
                0, 0x3c00, 0, 0x3a00,
                0, 0, 0x3c00, 0x3400,
                0x3c00, 0x3c00, 0x3c00, 0x3800,
            ]),
            width: 2,
            height: 2,
            format: 'rgba16float',
            scaleMode: 'nearest',
        });

        // uploads empty, then a partial update fills only the green and blue texels
        const partialData = new Uint8Array(16);
        const partial = new BufferImageSource({
            resource: partialData, width: 2, height: 2, format: 'rgba8unorm', scaleMode: 'nearest',
        });

        renderer.texture.initSource(partial);
        partialData.set(texels);
        partial.update(1, 3);

        [bytes, halves, partial].forEach((source, i) =>
        {
            const sprite = new Sprite(new Texture({ source }));

            sprite.setSize(40);
            sprite.position.set(2 + (i * 42), 44);
            scene.addChild(sprite);
        });
    },
};

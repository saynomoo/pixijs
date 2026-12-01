import { BufferImageSource } from '../sources/BufferImageSource';
import { Texture } from '../Texture';
import { describeLocalOnly, getWebGLRenderer, getWebGPURenderer } from '@test-utils';

import type { WebGPURenderer } from '../../../gpu/WebGPURenderer';
import type { TextureShapeOptions, TextureSourceOptions } from '../sources/TextureSource';

const WIDTH = 4;
const HEIGHT = 4;

function createSource()
{
    const data = new Uint8Array(WIDTH * HEIGHT * 4);
    const source = new BufferImageSource({ resource: data, width: WIDTH, height: HEIGHT, format: 'rgba8unorm' });

    return { data, source };
}

function uploadedTexels(pixels: ArrayLike<number>): number[]
{
    const out: number[] = [];

    for (let i = 0; i < WIDTH * HEIGHT; i++)
    {
        if (pixels[i * 4] === 255) out.push(i);
    }

    return out;
}

function range(start: number, end: number): number[]
{
    return Array.from({ length: end - start }, (_, i) => start + i);
}

type Update = (source: BufferImageSource) => void;

/**
 * Registers the cases shared by every backend.
 * @param readBackAfterUpdate - uploads zeros, fills the buffer with 255, runs `update` against the
 * source and returns the texels that reached the GPU. With `bindFirst` false the helper binds the
 * source only after `update`, so the first upload is the full one.
 */
function itUploadsRanges(readBackAfterUpdate: (update: Update, bindFirst?: boolean) => Promise<number[]>)
{
    it('should upload the whole buffer when no range is given', async () =>
    {
        expect(await readBackAfterUpdate((source) => source.update())).toEqual(range(0, 16));
    });

    it('should upload only the texels in the range', async () =>
    {
        expect(await readBackAfterUpdate((source) => source.update(5, 11))).toEqual(range(5, 11));
    });

    it('should upload a range spanning partial and whole rows', async () =>
    {
        expect(await readBackAfterUpdate((source) => source.update(3, 14))).toEqual(range(3, 14));
    });

    it('should not keep the range for an upload outside update', async () =>
    {
        // a bare 'update' emit is what cube faces and getPo2TextureFromSource send
        expect(await readBackAfterUpdate((source) =>
        {
            source.update(5, 11);
            source.emit('update', source);
        })).toEqual(range(0, 16));
    });

    it('should upload the whole buffer when the source is first bound after a ranged update', async () =>
    {
        expect(await readBackAfterUpdate((source) => source.update(5, 11), false)).toEqual(range(0, 16));
    });
}

type ReadBack = (source: BufferImageSource, update?: Update) => Promise<number[]>;

/**
 * Registers the alpha cases shared by every backend.
 * @param readBack - uploads the source, runs `update` against it, and returns the texture's bytes
 */
function itPremultiplies(readBack: ReadBack)
{
    it('should premultiply a default buffer as it uploads, leaving the buffer alone', async () =>
    {
        const { data, source } = createSource();

        data.fill(128);

        const pixels = await readBack(source);

        expect(pixels.slice(0, 4)).toEqual([64, 64, 64, 128]);
        expect(data.every((value) => value === 128)).toBe(true);
    });

    it('should premultiply only the texels of a partial update', async () =>
    {
        const { data, source } = createSource();
        const pixels = await readBack(source, () =>
        {
            data.fill(128);
            source.update(5, 11);
        });

        expect(pixels).toEqual(range(0, 16).flatMap((i) => (i >= 5 && i < 11 ? [64, 64, 64, 128] : [0, 0, 0, 0])));
    });

    it('should premultiply each row of a buffer with spare bytes at the end', async () =>
    {
        const source = new BufferImageSource({
            resource: new Uint8Array([200, 100, 50, 128, 40, 80, 160, 64, 9, 9, 9, 9, 9, 9, 9, 9]),
            width: 1,
            height: 2,
            format: 'rgba8unorm',
        });
        const pixels = await readBack(source);

        expect(pixels).toEqual([100, 50, 25, 128, 10, 20, 40, 64]);
    });

    it.each(['no-premultiply-alpha', 'premultiplied-alpha'] as const)('should upload a %s buffer as it is', async (mode) =>
    {
        const source = new BufferImageSource({
            resource: new Uint8Array(WIDTH * HEIGHT * 4).fill(128),
            width: WIDTH,
            height: HEIGHT,
            format: 'rgba8unorm',
            alphaMode: mode,
        });
        const pixels = await readBack(source);

        expect(pixels.slice(0, 4)).toEqual([128, 128, 128, 128]);
    });
}

/**
 * Copies a 2D source's texels back from WebGPU, packed row after row.
 * @param renderer - the renderer holding the texture
 * @param source - the uploaded source
 * @param texelBytes - bytes per texel of the source's format
 */
async function readGpuTexels(renderer: WebGPURenderer, source: BufferImageSource, texelBytes = 4): Promise<Uint8Array>
{
    const device = renderer.gpu.device;
    const { pixelWidth: width, pixelHeight: height } = source;
    const rowBytes = width * texelBytes;
    const readBuffer = device.createBuffer({
        size: 256 * height,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();

    encoder.copyTextureToBuffer(
        { texture: renderer.texture.getGpuSource(source) },
        { buffer: readBuffer, bytesPerRow: 256 },
        [width, height]
    );
    device.queue.submit([encoder.finish()]);

    await readBuffer.mapAsync(GPUMapMode.READ);
    const rows = new Uint8Array(readBuffer.getMappedRange());
    const texels = new Uint8Array(rowBytes * height);

    for (let y = 0; y < height; y++) texels.set(rows.subarray(y * 256, (y * 256) + rowBytes), y * rowBytes);

    readBuffer.destroy();

    return texels;
}

describe('BufferImageSource', () =>
{
    describe.each([1, 2] as const)('WebGL%i', (preferWebGLVersion) =>
    {
        async function readBackAfterUpdate(update: Update, bindFirst = true): Promise<number[]>
        {
            const renderer = await getWebGLRenderer({ preferWebGLVersion });
            const { data, source } = createSource();
            const texture = new Texture({ source });

            if (bindFirst) renderer.texture.initSource(source);

            data.fill(255);
            update(source);

            renderer.texture.initSource(source);

            const { pixels } = renderer.texture.getPixels(texture);

            renderer.destroy();

            return uploadedTexels(pixels);
        }

        itUploadsRanges(readBackAfterUpdate);

        itPremultiplies(async (source, update) =>
        {
            const renderer = await getWebGLRenderer({ preferWebGLVersion });

            renderer.texture.initSource(source);
            update?.(source);

            const { pixels } = renderer.texture.getPixels(new Texture({ source }));

            renderer.destroy();

            return Array.from(pixels);
        });
    });

    describeLocalOnly('WebGPU', () =>
    {
        async function readBackAfterUpdate(update: Update, bindFirst = true): Promise<number[]>
        {
            const renderer = await getWebGPURenderer();
            const { data, source } = createSource();

            if (bindFirst) renderer.texture.initSource(source);

            data.fill(255);
            update(source);

            renderer.texture.initSource(source);

            const pixels = await readGpuTexels(renderer, source);

            renderer.destroy();

            return uploadedTexels(pixels);
        }

        itUploadsRanges(readBackAfterUpdate);

        itPremultiplies(async (source, update) =>
        {
            const renderer = await getWebGPURenderer();

            renderer.texture.initSource(source);
            update?.(source);

            const pixels = await readGpuTexels(renderer, source);

            renderer.destroy();

            return Array.from(pixels);
        });

        it('should premultiply the other formats to the values WebGL stores', async () =>
        {
            const renderer = await getWebGPURenderer();
            // halves of 0.1, 0.2 and 0.55 at alpha 0.7, whose products WebGL truncates rather than rounds
            const half = new BufferImageSource({
                resource: new Uint16Array([0x2e66, 0x3266, 0x3866, 0x399a]), width: 1, height: 1, format: 'rgba16float',
            });
            // 75, 600 and 1023 at alpha 1/3 give 24, 199 and 341 through WebGL's float32 steps, not 25, 200 and 341
            const packed = new BufferImageSource({
                resource: new Uint32Array([0x7ff9604b]), width: 1, height: 1, format: 'rgb10a2unorm',
            });
            // float texels in a byte view at an offset that a Float32Array can't start at
            const bytes = new Uint8Array(17);

            bytes.set(new Uint8Array(new Float32Array([0.5, 1, 2, 0.5]).buffer), 1);

            const float = new BufferImageSource({
                resource: bytes.subarray(1), width: 1, height: 1, format: 'rgba32float',
            });
            const bare = new BufferImageSource({
                resource: new Uint8Array([200, 100, 50, 128]).buffer, width: 1, height: 1, format: 'rgba8unorm',
            });

            for (const source of [half, packed, float, bare]) renderer.texture.initSource(source);

            expect(Array.from(new Uint16Array((await readGpuTexels(renderer, half, 8)).buffer)))
                .toEqual([0x2c7a, 0x307a, 0x3628, 0x399a]);
            expect(Array.from(new Uint32Array((await readGpuTexels(renderer, packed)).buffer))).toEqual([0x55531c18]);
            expect(Array.from(new Float32Array((await readGpuTexels(renderer, float, 16)).buffer)))
                .toEqual([0.25, 0.5, 1, 0.5]);
            expect(Array.from(await readGpuTexels(renderer, bare))).toEqual([100, 50, 25, 128]);

            renderer.destroy();
        });

        const singleLayerShapes: (TextureShapeOptions & TextureSourceOptions)[] = [
            { depth: 1 },
            { viewDimension: '2d-array', arrayLayerCount: 1 },
        ];

        it.each(singleLayerShapes)(
            'should upload a one-slice or one-layer %j texture as it is, as WebGL does',
            async (shape) =>
            {
                const renderer = await getWebGPURenderer();
                const source = new BufferImageSource({
                    resource: new Uint8Array([128, 128, 128, 128]), width: 1, height: 1, format: 'rgba8unorm', ...shape,
                });

                renderer.texture.initSource(source);

                const pixels = await readGpuTexels(renderer, source);

                expect(Array.from(pixels)).toEqual([128, 128, 128, 128]);

                renderer.destroy();
            },
        );
    });
});

describe('BufferImageSource with depth', () =>
{
    function readSliceRed(gl: WebGL2RenderingContext, texture: WebGLTexture, layer: number): number
    {
        const framebuffer = gl.createFramebuffer();
        const pixel = new Uint8Array(4);

        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, texture, 0, layer);
        expect(gl.checkFramebufferStatus(gl.FRAMEBUFFER)).toBe(gl.FRAMEBUFFER_COMPLETE);
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
        gl.deleteFramebuffer(framebuffer);

        return pixel[0];
    }

    it.each<TextureShapeOptions & TextureSourceOptions>([{ depth: 3 }, { arrayLayerCount: 3 }])(
        'should upload and update the slices of %j on WebGL2',
        async (shape) =>
        {
            const renderer = await getWebGLRenderer({ preferWebGLVersion: 2 });
            const gl = renderer.gl;
            const resource = new Uint8Array(2 * 2 * 3 * 4);

            for (let z = 0; z < 3; z++) resource.fill((z * 50) + 10, z * 16, (z + 1) * 16);

            const source = new BufferImageSource({ resource, width: 2, height: 2, ...shape, format: 'rgba8unorm' });

            renderer.texture.initSource(source);

            const glTexture = renderer.texture.getGlSource(source).texture;

            expect(readSliceRed(gl, glTexture, 2)).toBe(110);
            expect(gl.getError()).toBe(gl.NO_ERROR);

            // same size, so this goes through texSubImage3D
            resource.fill(200, 32, 48);
            source.update();

            expect(readSliceRed(gl, glTexture, 2)).toBe(200);
            expect(gl.getError()).toBe(gl.NO_ERROR);

            renderer.destroy();
        },
    );

    it('should allocate a buffer for every slice or layer when none is given', () =>
    {
        expect((new BufferImageSource({ width: 2, height: 2, depth: 3 }).resource as Float32Array).length).toBe(48);
        expect((new BufferImageSource({ width: 2, height: 2, arrayLayerCount: 3 }).resource as Float32Array).length)
            .toBe(48);
    });

    it('should default 3D and array textures to no-premultiply-alpha', () =>
    {
        const data = new Uint8Array(2 * 2 * 2 * 4);

        expect(new BufferImageSource({ resource: data, width: 2, height: 2, depth: 2 }).alphaMode)
            .toBe('no-premultiply-alpha');
        expect(new BufferImageSource({ resource: data, width: 2, height: 2, arrayLayerCount: 2 }).alphaMode)
            .toBe('no-premultiply-alpha');
        expect(new BufferImageSource({ resource: data, width: 2, height: 4 }).alphaMode)
            .toBe('premultiply-alpha-on-upload');
    });

    it('should reject a partial update of a 3D texture', () =>
    {
        const source = new BufferImageSource({ resource: new Uint8Array(2 * 2 * 2 * 4), width: 2, height: 2, depth: 2 });

        expect(() => source.update(0, 4)).toThrow('uploads whole');
        expect(() => source.update()).not.toThrow();
    });
});

import { Rectangle } from '../../../../../maths/shapes/Rectangle';
import { getTexelRangeRects } from '../../../shared/texture/utils/getTexelRangeRects';

import type { TEXTURE_FORMATS } from '../../../shared/texture/const';
import type { BufferImageSource } from '../../../shared/texture/sources/BufferImageSource';
import type { GPU } from '../../GpuDeviceSystem';
import type { GpuTextureUploader } from './GpuTextureUploader';

const tempRects = [new Rectangle(), new Rectangle(), new Rectangle()];

type ScratchArray = Uint8Array | Uint16Array | Uint32Array | Float32Array;
type ScratchArrayType<T extends ScratchArray> = new (buffer: ArrayBuffer) => T;

// texels are copied here and premultiplied in place; writeTexture copies them out, so one buffer serves every
// upload. Large uploads go in chunks of rows so the buffer stays this small
const MAX_SCRATCH_BYTES = 4 * 1024 * 1024;
let scratch = new ArrayBuffer(0);
const scratchViews = new Map<ScratchArrayType<ScratchArray>, ScratchArray>();

function scratchView<T extends ScratchArray>(Type: ScratchArrayType<T>): T
{
    let view = scratchViews.get(Type) as T;

    if (!view)
    {
        view = new Type(scratch);
        scratchViews.set(Type, view);
    }

    return view;
}

const float32 = new Float32Array(1);
const float32Bits = new Uint32Array(float32.buffer);

// every half's float value, built on first use: decoding each channel with `2 **` is far slower
let halfToFloat: Float32Array = null;

function buildHalfToFloat(): Float32Array
{
    const table = new Float32Array(65536);

    for (let half = 0; half < 65536; half++)
    {
        const exponent = (half >> 10) & 0x1f;
        const mantissa = half & 0x3ff;
        let value: number;

        if (exponent === 0) value = mantissa * (2 ** -24);
        else if (exponent === 31) value = mantissa ? NaN : Infinity;
        else value = (1024 + mantissa) * (2 ** (exponent - 25));

        table[half] = half & 0x8000 ? -value : value;
    }

    return table;
}

// rounds toward zero, as Chromium does when WebGL premultiplies a HALF_FLOAT upload
function floatToHalf(value: number): number
{
    float32[0] = value;

    const bits = float32Bits[0];
    const sign = (bits >>> 16) & 0x8000;
    const exponent = ((bits >>> 23) & 0xff) - 112;
    const mantissa = bits & 0x7fffff;

    if (exponent >= 31) return sign | (exponent === 143 && mantissa ? 0x7e00 : 0x7c00);
    if (exponent <= 0) return exponent < -10 ? sign : sign | ((mantissa | 0x800000) >> (14 - exponent));

    return sign | (exponent << 10) | (mantissa >> 13);
}

function premultiplyUnorm8(count: number)
{
    const texels = scratchView(Uint8Array);

    // alpha is the fourth byte in rgba and bgra alike
    for (let i = 0; i < count * 4; i += 4)
    {
        const alpha = texels[i + 3];

        texels[i] = (texels[i] * alpha / 255) | 0;
        texels[i + 1] = (texels[i + 1] * alpha / 255) | 0;
        texels[i + 2] = (texels[i + 2] * alpha / 255) | 0;
    }
}

const INV_1023 = Math.fround(1 / 1023);
const INV_3 = Math.fround(1 / 3);

function premultiplyRgb10a2(count: number)
{
    const texels = scratchView(Uint32Array);
    const fround = Math.fround;

    // the float32 steps reproduce Chromium's WebGL result exactly, rounding included
    for (let i = 0; i < count; i++)
    {
        const texel = texels[i];
        const alpha = texel >>> 30;
        const scale = fround(alpha * INV_3);
        let out = alpha << 30;

        for (let shift = 0; shift < 30; shift += 10)
        {
            out |= fround(fround(fround(((texel >>> shift) & 1023) * INV_1023) * scale) * 1023) << shift;
        }

        texels[i] = out;
    }
}

function premultiplyFloat16(count: number)
{
    const texels = scratchView(Uint16Array);
    const toFloat = halfToFloat ??= buildHalfToFloat();

    for (let i = 0; i < count * 4; i += 4)
    {
        const alpha = toFloat[texels[i + 3]];

        texels[i] = floatToHalf(toFloat[texels[i]] * alpha);
        texels[i + 1] = floatToHalf(toFloat[texels[i + 1]] * alpha);
        texels[i + 2] = floatToHalf(toFloat[texels[i + 2]] * alpha);
    }
}

function premultiplyFloat32(count: number)
{
    const texels = scratchView(Float32Array);

    for (let i = 0; i < count * 4; i += 4)
    {
        const alpha = texels[i + 3];

        texels[i] *= alpha;
        texels[i + 1] *= alpha;
        texels[i + 2] *= alpha;
    }
}

// the formats WebGL premultiplies on a 2D buffer upload, with their texel size in bytes. Integer formats are
// skipped there, Chromium hangs on a premultiplied rgba8snorm upload, and formats without alpha have nothing to do
const premultipliers: Partial<Record<TEXTURE_FORMATS, { texelBytes: number, premultiply: (count: number) => void }>> = {
    rgba8unorm: { texelBytes: 4, premultiply: premultiplyUnorm8 },
    'rgba8unorm-srgb': { texelBytes: 4, premultiply: premultiplyUnorm8 },
    bgra8unorm: { texelBytes: 4, premultiply: premultiplyUnorm8 },
    'bgra8unorm-srgb': { texelBytes: 4, premultiply: premultiplyUnorm8 },
    rgb10a2unorm: { texelBytes: 4, premultiply: premultiplyRgb10a2 },
    rgba16float: { texelBytes: 8, premultiply: premultiplyFloat16 },
    rgba32float: { texelBytes: 16, premultiply: premultiplyFloat32 },
};

/** @internal */
export const gpuUploadBufferImageResource = {

    type: 'image',

    upload(source: BufferImageSource, gpuTexture: GPUTexture, gpu: GPU, originZOverride = 0)
    {
        const resource = source.resource;

        const width = source.pixelWidth | 0;
        const height = source.pixelHeight | 0;

        // a 3D texture's slices or a 2D array's layers, copied as one box; partial ranges only reach 2D textures
        const depth = source.depthOrArrayLayers;

        const bytesPerPixel = resource.byteLength / (width * height * depth);

        if (depth > 1)
        {
            gpu.device.queue.writeTexture(
                { texture: gpuTexture, origin: { x: 0, y: 0, z: originZOverride } },
                resource as ArrayBuffer,
                { offset: 0, rowsPerImage: height, bytesPerRow: width * bytesPerPixel },
                { width, height, depthOrArrayLayers: depth }
            );

            return;
        }

        // writeTexture copies bytes as they are, so premultiply on the CPU to match what WebGL uploads.
        // WebGL can't premultiply a 3D or array texture, even one with a single slice or layer
        const premultiplier = source.alphaMode === 'premultiply-alpha-on-upload'
            && source.viewDimension !== '3d' && source.viewDimension !== '2d-array'
            ? premultipliers[source.format] : null;
        const count = getTexelRangeRects(source._updateStart, source._updateEnd, width, height, tempRects);

        for (let i = 0; i < count; i++)
        {
            const rect = tempRects[i];

            if (!premultiplier)
            {
                gpu.device.queue.writeTexture(
                    { texture: gpuTexture, origin: { x: rect.x, y: rect.y, z: originZOverride } },
                    resource as ArrayBuffer,
                    {
                        offset: ((rect.y * width) + rect.x) * bytesPerPixel,
                        rowsPerImage: rect.height,
                        bytesPerRow: width * bytesPerPixel,
                    },
                    { width: rect.width, height: rect.height, depthOrArrayLayers: 1 }
                );

                continue;
            }

            // each rect is a contiguous run of texels in the buffer
            const rowBytes = rect.width * premultiplier.texelBytes;
            const rowsPerChunk = Math.max(1, Math.floor(MAX_SCRATCH_BYTES / rowBytes));

            for (let y = 0; y < rect.height; y += rowsPerChunk)
            {
                const rows = Math.min(rowsPerChunk, rect.height - y);
                const byteLength = rows * rowBytes;
                const byteOffset = (((rect.y + y) * width) + rect.x) * premultiplier.texelBytes;

                if (scratch.byteLength < byteLength)
                {
                    scratch = new ArrayBuffer(byteLength);
                    scratchViews.clear();
                }

                scratchView(Uint8Array).set(ArrayBuffer.isView(resource)
                    ? new Uint8Array(resource.buffer, resource.byteOffset + byteOffset, byteLength)
                    : new Uint8Array(resource, byteOffset, byteLength));
                premultiplier.premultiply(rows * rect.width);

                gpu.device.queue.writeTexture(
                    { texture: gpuTexture, origin: { x: rect.x, y: rect.y + y, z: originZOverride } },
                    scratch,
                    { offset: 0, rowsPerImage: rows, bytesPerRow: rowBytes },
                    { width: rect.width, height: rows, depthOrArrayLayers: 1 }
                );
            }
        }
    }
} as GpuTextureUploader<BufferImageSource>;

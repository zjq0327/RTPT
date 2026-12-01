import Params;
import LoadShadingData;
import Scene.Scene;
import Utils.Math.Ray;
import Utils.Sampling.TinyUniformSampleGenerator;

uint spatialReuseSeed(RestirPathTracerParams params, int roundCount, int roundIndex)
{
    return (kCandidateSamples + 1 + roundCount) * params.seed + kCandidateSamples + 1 + roundIndex;
}

// A transform is shared by every pixel, every slot, and both passes in a round.
// Transform positions into the tiled LUT, then undo its orientation on the delta.
struct SpatialPairingTransform
{
    uint2 translation;
    bool flipX;
    bool flipY;
    bool transpose;

    __init(uint2 frameDim, uint seed)
    {
        var sg = TinyUniformSampleGenerator(frameDim + 1, seed);
        uint r = sg.next();
        translation = uint2((r & 0x7fffu) % frameDim.x, ((r >> 15) & 0x3fffu) % frameDim.y);
        flipX = (r & (1u << 29)) != 0;
        flipY = (r & (1u << 30)) != 0;
        transpose = (r & (1u << 31)) != 0;
    }

    int2 neighbor(uint2 pixel, uint slot, StructuredBuffer<uint> deltas, StructuredBuffer<uint> sizes)
    {
        uint size = sizes[slot];
        uint2 p = (pixel + translation) % size;
        if (flipX) p.x = size - 1u - p.x;
        if (flipY) p.y = size - 1u - p.y;
        if (transpose) p = p.yx;
        uint packed = deltas[256u * 256u * slot + p.y * size + p.x];
        int2 delta = int2(packed & 255u, (packed >> 8) & 255u) - 128;
        if (transpose) delta = delta.yx;
        if (flipX) delta.x = -delta.x;
        if (flipY) delta.y = -delta.y;
        return int2(pixel) + delta;
    }
};

uint spatialPixelIndex(uint2 pixel, uint2 frameDim)
{
    return pixel.y * frameDim.x + pixel.x;
}

ShadingData loadSpatialPrimary(uint2 pixel, uint2 frameDim, Texture2D<PackedHitInfo> vbuffer, out PackedHitInfo packed)
{
    ShadingData sd = {};
    packed = vbuffer[pixel];
    if (packed.x != 0)
    {
        HitInfo hit;
        hit.unpack(packed);
        Ray ray = gScene.camera.computeRayPinhole(pixel, frameDim);
        sd = loadShadingData(hit, -ray.dir, true);
    }
    return sd;
}

bool acceptsSpatialGeometry(ShadingData center, ShadingData neighbor, bool rejectByFeature)
{
    if (!rejectByFeature) return true;
    float3 camera = gScene.camera.data.posW;
    float dCenter = distance(camera, center.posW);
    float dNeighbor = distance(camera, neighbor.posW);
    return dot(center.N, neighbor.N) >= 0.5f && abs(dCenter - dNeighbor) < 0.1f * max(dCenter, dNeighbor);
}

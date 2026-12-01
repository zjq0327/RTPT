import Params;
import LoadShadingData;
import PathReservoir;
import Shift;
import SpatialPairing;
import Scene.Scene;
import Utils.Debug.PixelDebug;
import Rendering.Utils.PixelStats;

#if SPATIAL_NEIGHBOR_COUNT > 0
StructuredBuffer<uint> pairingDeltaTextures;
StructuredBuffer<uint> pairingDeltaTextureSizes;
RWStructuredBuffer<uint> neighborValidMask;
RWStructuredBuffer<float4> precomputedShiftBuffer;

struct SpatialPrecomputePass
{
    RestirPathTracerParams params;
    Texture2D<PackedHitInfo> vbuffer;
    StructuredBuffer<PathReservoir> outputReservoirs;
    int gNumSpatialRounds;
    int gSpatialRoundId;
    bool gFeatureBasedRejection;

    void execute(uint2 pixel)
    {
        if (any(pixel >= params.frameDim)) return;
        printSetPixel(pixel);
        logSetPixel(pixel);
        uint index = spatialPixelIndex(pixel, params.frameDim);
        uint validMask = 0;
        PackedHitInfo centerHit;
        ShadingData center = loadSpatialPrimary(pixel, params.frameDim, vbuffer, centerHit);
        if (centerHit.x != 0)
        {
            var transform = SpatialPairingTransform(params.frameDim, spatialReuseSeed(params, gNumSpatialRounds, gSpatialRoundId));
            float4 centerMass = -1.f;
            for (int i = 0; i < SPATIAL_NEIGHBOR_COUNT; ++i)
            {
                int2 partner = transform.neighbor(pixel, i, pairingDeltaTextures, pairingDeltaTextureSizes);
                if (any(partner < 0) || any(uint2(partner) >= params.frameDim) || all(partner == int2(pixel))) continue;
                PackedHitInfo neighborHit;
                ShadingData neighbor = loadSpatialPrimary(partner, params.frameDim, vbuffer, neighborHit);
                if (neighborHit.x == 0 || !acceptsSpatialGeometry(center, neighbor, gFeatureBasedRejection)) continue;
                validMask |= 1u << i;
                PathReservoir source = outputReservoirs[params.getReservoirOffset(partner)];
                float4 neighborMass = -1.f;
                float jacobian;
                float3 F = computeShiftedIntegrand<0>(centerMass, neighborMass, params, jacobian, center, neighbor, source, true);
                precomputedShiftBuffer[index * SPATIAL_NEIGHBOR_COUNT + i] = float4(F, jacobian);
            }
        }
        // A zero shift is still a geometrically valid neighbor for Pairwise MIS.
        // The reciprocal acceptance test makes both directions available under this bit.
        neighborValidMask[index] = validMask;
    }
};

cbuffer CB
{
    SpatialPrecomputePass gPass;
}
#endif

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
#if SPATIAL_NEIGHBOR_COUNT > 0
    gPass.execute(dispatchThreadId.xy);
#endif
}

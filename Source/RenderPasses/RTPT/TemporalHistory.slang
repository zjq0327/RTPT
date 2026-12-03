/***************************************************************************
 # Copyright (c) 2022, Daqi Lin.  All rights reserved.
 **************************************************************************/
import Params;
import PathReservoir;
import StaticParams;
import LoadShadingData;
import Scene.Scene;
import Scene.ShadingData;
import Utils.Sampling.TinyUniformSampleGenerator;
import Utils.Math.Ray;

// The refresh and merge dispatches address this record by the current pixel.
// Keep the original history reservoir available for its Talbot self term.
struct TemporalReplayResult
{
    float incidentR;
    float incidentG;
    float incidentB;
    uint packedWi;
    int flags;
    float lightPdfOrSharcSurvival;
#if USE_RUSSIAN_ROULETTE
    float survivalJacobian;
#endif
};

struct TemporalHistoryData
{
    RestirPathTracerParams params;
    Texture2D<PackedHitInfo> vbuffer;
    Texture2D<PackedHitInfo> temporalVbuffer;
    Texture2D<float2> motionVectors;
    RWStructuredBuffer<PathReservoir> outputReservoirs;
    RWStructuredBuffer<PathReservoir> temporalReservoirs;
    RWStructuredBuffer<TemporalReplayResult> temporalReplayResults;
    RWTexture2D<float4> outputColor;
    Texture2D<float4> directLighting;
    bool useDirectLighting;
    int gNumSpatialRounds;
    bool gIsLastRound;
    bool gEnableTemporalReprojection;
    float gTemporalHistoryLength;

    uint replayResultIndex(uint2 pixel)
    {
        return pixel.y * params.frameDim.x + pixel.x;
    }

    TinyUniformSampleGenerator createSampleGenerator(uint2 pixel)
    {
        return TinyUniformSampleGenerator(pixel, (kCandidateSamples + 1 + gNumSpatialRounds) * params.seed + kCandidateSamples);
    }

    // Both dispatches must consume the same reprojection draw and validate the same history hit.
    bool findHistoryPixel(uint2 pixel, inout TinyUniformSampleGenerator sg, out int2 prevPixel, out PackedHitInfo prevHit)
    {
        prevPixel = pixel;
        if (gEnableTemporalReprojection)
            prevPixel = pixel + motionVectors[pixel] * params.frameDim + sampleNext2D(sg);
        prevHit = 0;
        if (any(prevPixel < 0) || any(prevPixel >= int2(params.frameDim))) return false;
        prevHit = temporalVbuffer[prevPixel];
        return prevHit.x != 0;
    }
};

cbuffer CB
{
    TemporalHistoryData gPathReusePass;
}

ShadingData loadTemporalSurface(PackedHitInfo packed, Ray ray)
{
    HitInfo hit;
    hit.unpack(packed);
    return loadShadingData(hit, -ray.dir, true);
}

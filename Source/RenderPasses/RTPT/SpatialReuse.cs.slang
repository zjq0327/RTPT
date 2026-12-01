/**
 * Copyright (c) 2022, Daqi Lin. All rights reserved.
 */
import Params;
import Shift;
import SpatialPairing;
import Scene.HitInfo;
import Scene.ShadingData;
import PathReservoir;
import PathTracer;
import Scene.Scene;
import Utils.Debug.PixelDebug;
import Rendering.Utils.PixelStats;
import Utils.Sampling.TinyUniformSampleGenerator;
import RenderPasses.Shared.Denoising.NRDData;
import RenderPasses.Shared.Denoising.NRDBuffers;
import RenderPasses.Shared.Denoising.NRDConstants;
import NRDHelpers;

#ifndef PG_SPATIAL_STATS
#define PG_SPATIAL_STATS 0
#endif

#if SPATIAL_NEIGHBOR_COUNT > 0
StructuredBuffer<uint> pairingDeltaTextures;
StructuredBuffer<uint> pairingDeltaTextureSizes;
StructuredBuffer<uint> neighborValidMask;
StructuredBuffer<float4> precomputedShiftBuffer;
#endif

struct PathReusePass
{
    RestirPathTracerParams params;
    Texture2D<PackedHitInfo> vbuffer;
    RWTexture2D<float4> outputColor;
    StructuredBuffer<PathReservoir> outputReservoirs;
    RWStructuredBuffer<PathReservoir> temporalReservoirs;

    int gSpatialRoundId;
    int gNumSpatialRounds;
    bool gIsLastRound;

    Texture2D<float4> directLighting;
    bool useDirectLighting;

    void resample(uint2 pixel)
    {
        PackedHitInfo centralPrimaryHit = vbuffer[pixel];
        if (centralPrimaryHit.x == 0) return;

        uint reuseSeed = spatialReuseSeed(params, gNumSpatialRounds, gSpatialRoundId);
        var sg = TinyUniformSampleGenerator(pixel, reuseSeed);
        // Preserve the draw order for reservoir resampling after removing the offset sampler.
        sampleNext1D(sg);

        uint centralOffset = params.getReservoirOffset(pixel);
        PathReservoir centralReservoir = outputReservoirs[centralOffset];
        PathReservoir dstReservoir = centralReservoir;
        dstReservoir.init();

        int validNeighborCount = 0;
        float canonicalWeight = 1.f;
#if SPATIAL_NEIGHBOR_COUNT > 0
        const int neighborCount = SPATIAL_NEIGHBOR_COUNT;
        var transform = SpatialPairingTransform(params.frameDim, reuseSeed);
        uint centralPixelIndex = spatialPixelIndex(pixel, params.frameDim);
        uint mask = neighborValidMask[centralPixelIndex];

        for (int i = 0; i < neighborCount; ++i)
        {
            if ((mask & (1u << i)) == 0) continue;

            int2 neighborPixel = transform.neighbor(pixel, i, pairingDeltaTextures, pairingDeltaTextureSizes);
            PathReservoir neighborReservoir = outputReservoirs[params.getReservoirOffset(neighborPixel)];
            ++validNeighborCount;

            uint neighborPixelIndex = spatialPixelIndex(neighborPixel, params.frameDim);
            float4 outbound = precomputedShiftBuffer[neighborPixelIndex * neighborCount + i];
            float4 inbound = precomputedShiftBuffer[centralPixelIndex * neighborCount + i];
            float prefixApproxPdf = PathReservoir::computeWeight(outbound.xyz) * outbound.w;
            float dstJacobian = inbound.w;

            canonicalWeight += 1.f;
            if (prefixApproxPdf > 0.f)
                canonicalWeight -= prefixApproxPdf * neighborReservoir.M / (prefixApproxPdf * neighborReservoir.M + centralReservoir.M * PathReservoir::computeWeight(centralReservoir.F) / neighborCount);

            PathReservoir tempDstReservoir = dstReservoir;
            bool possibleToBeSelected = mergeEvaluatedShift(inbound.xyz, dstJacobian, tempDstReservoir, neighborReservoir, sg, 1.f, true);

            float neighborWeight = 0.f;
            if (possibleToBeSelected)
            {
                neighborWeight = PathReservoir::computeWeight(neighborReservoir.F) / dstJacobian * neighborReservoir.M
                    / ((PathReservoir::computeWeight(neighborReservoir.F) / dstJacobian) * neighborReservoir.M + PathReservoir::computeWeight(tempDstReservoir.F) * centralReservoir.M / neighborCount);
                if (isnan(neighborWeight) || isinf(neighborWeight)) neighborWeight = 0.f;
            }

            mergeReservoirWithResamplingMIS(params, tempDstReservoir.F, dstJacobian, dstReservoir, tempDstReservoir, neighborReservoir, sg, true, neighborWeight);
        }
#endif

        bool selectedCenter = mergeReservoirWithResamplingMIS(params, centralReservoir.F, 1.f,
            dstReservoir, centralReservoir, centralReservoir, sg, true, canonicalWeight);

        if (dstReservoir.weight > 0.f)
        {
            dstReservoir.finalizeGRIS();
            dstReservoir.weight /= validNeighborCount + 1;
        }
#if PG_SPATIAL_STATS && SPATIAL_NEIGHBOR_COUNT > 0
        if (validNeighborCount > 0) InterlockedAdd(pgSpatialCounts[6], uint(validNeighborCount));
        if (!selectedCenter && dstReservoir.weight > 0.f && isfinite(dstReservoir.weight))
            InterlockedAdd(pgSpatialCounts[7], 1u);
#endif

        float3 color = dstReservoir.F * dstReservoir.weight;
        if (dstReservoir.weight < 0.f) dstReservoir.weight = 0.f;
        if (isnan(dstReservoir.weight) || isinf(dstReservoir.weight)) dstReservoir.weight = 0.f;
        temporalReservoirs[centralOffset] = dstReservoir;

        if (any(isnan(color) || isinf(color) || color < 0.f)) color = 0.f;
        if (gIsLastRound)
        {
            if (useDirectLighting)
            {
                color += directLighting[pixel].rgb;
                if (any(isnan(color) || isinf(color))) color = 0.f;
            }

            outputColor[pixel] += float4(color / kSamplesPerPixel, 1.f);

            if (kOutputNRDData)
            {
                ShadingData centralPrimarySd = loadSpatialPrimary(pixel, params.frameDim, vbuffer, centralPrimaryHit);
                gPathTracer.writeNRDReservoir(pixel, centralPrimarySd, dstReservoir, gPathTracer.nrdDeltaDirect[pixel]);
            }
        }
    }

    void execute(uint2 pixel)
    {
        if (any(pixel >= params.frameDim)) return;
        printSetPixel(pixel);
        logSetPixel(pixel);
        resample(pixel);
    }
};

cbuffer CB
{
    PathReusePass gPathReusePass;
}

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    gPathReusePass.execute(dispatchThreadId.xy);
}

/***************************************************************************
 # Copyright (c) 2022, Daqi Lin.  All rights reserved.
 **************************************************************************/
import TemporalHistory;
import StaticParams;
import Shift;
import PathTracer;
import PathReservoir;
import Scene.Scene;
import Scene.HitInfo;
import Scene.ShadingData;
import RenderPasses.Shared.Denoising.NRDBuffers;
import Utils.Debug.PixelDebug;
import Rendering.Utils.PixelStats;

extension TemporalHistoryData
{
    void finishTemporalPixel(uint2 pixel, ShadingData sd, PathReservoir winner)
    {
        if (!gIsLastRound) return;
        float3 color = winner.F * winner.weight;
        if (useDirectLighting) color += directLighting[pixel].rgb;
        if (any(isnan(color) || isinf(color))) color = 0.f;
        outputColor[pixel] += float4(color / kSamplesPerPixel, 1.f);
        if (kOutputNRDData)
            gPathTracer.writeNRDReservoir(pixel, sd, winner, gPathTracer.nrdDeltaDirect[pixel]);
    }

    void mergeHistory(uint2 pixel)
    {
        if (any(pixel >= params.frameDim)) return;
        printSetPixel(pixel);
        logSetPixel(pixel);

        PackedHitInfo hit = vbuffer[pixel];
        if (hit.x == 0) return;
        var primary = loadTemporalSurface(hit, gScene.camera.computeRayPinhole(pixel, params.frameDim));
        const uint offset = params.getReservoirOffset(pixel);
        PathReservoir fresh = outputReservoirs[offset];

        var sg = createSampleGenerator(pixel);
        int2 prevPixel;
        PackedHitInfo prevHit;
        if (!findHistoryPixel(pixel, sg, prevPixel, prevHit))
        {
            finishTemporalPixel(pixel, primary, fresh);
            return;
        }
        var prevPrimary = loadTemporalSurface(prevHit, gScene.camera.computeRayPinholePrevFrame(prevPixel, params.frameDim));
        PathReservoir history = temporalReservoirs[params.getReservoirOffset(prevPixel)];
        history.M = min(gTemporalHistoryLength * fresh.M, history.M);

        PathReservoir winner = fresh;
        winner.init();

        // Fresh candidate: evaluate the reverse shift for its Talbot denominator.
        float freshMisWeight = 0.f;
        if (fresh.weight > 0.f)
        {
            float reverseJacobian;
            float3 reverseF = computeShiftedIntegrand<1>(params, reverseJacobian, prevPrimary, primary, fresh, true, true);
            float self = PathReservoir::toScalar(fresh.F) * fresh.M;
            float sum = self + PathReservoir::toScalar(reverseF) * reverseJacobian * history.M;
            freshMisWeight = sum == 0.f ? 0.f : self / sum;
        }
        winner.mergeWithResamplingMIS(fresh.F, 1.f, fresh, sg, freshMisWeight);

        // History candidate: apply the refreshed suffix to a copy, preserving the original F for MIS.
        PathReservoir refreshed = history;
        float survivalJacobian = 1.f;
        if (kTemporalUpdateForDynamicScene && history.weight != 0.f)
        {
            TemporalReplayResult result = temporalReplayResults[replayResultIndex(pixel)];
            refreshed.rcVertexIrradiance[0] = float3(result.incidentR, result.incidentG, result.incidentB);
            refreshed.packedRcVertexWi = result.packedWi;
            refreshed.pathFlags.flags = result.flags;
            refreshed.lightPdfOrSharcSurvival = result.lightPdfOrSharcSurvival;
#if USE_RUSSIAN_ROULETTE
            survivalJacobian = result.survivalJacobian;
#endif
        }

        float forwardJacobian;
        float3 forwardF = computeShiftedIntegrand<1>(params, forwardJacobian, primary, prevPrimary, refreshed, true);
        forwardJacobian *= survivalJacobian;
        PathReservoir candidate = winner;
        bool validShift = mergeEvaluatedShift(forwardF, forwardJacobian, candidate, refreshed, sg, 1.f, true);
        float historyMisWeight = 0.f;
        if (validShift)
        {
            float self = PathReservoir::toScalar(history.F) / forwardJacobian * history.M;
            float sum = PathReservoir::toScalar(candidate.F) * fresh.M + self;
            historyMisWeight = sum == 0.f ? 0.f : self / sum;
        }
        bool selectedHistory = winner.mergeWithResamplingMIS(candidate.F, forwardJacobian, candidate, sg, historyMisWeight);
#if PG_TEMPORAL_STATS
        if (selectedHistory) InterlockedAdd(pgTemporalCounts[7], 1u);
#endif
        if (winner.weight > 0.f) winner.finalizeGRIS();
        if (winner.weight < 0.f || !isfinite(winner.weight)) winner.weight = 0.f;
        outputReservoirs[offset] = winner;
        finishTemporalPixel(pixel, primary, winner);
    }
};

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    gPathReusePass.mergeHistory(dispatchThreadId.xy);
}

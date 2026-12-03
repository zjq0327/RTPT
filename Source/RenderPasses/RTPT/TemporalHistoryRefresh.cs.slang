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
import Utils.Debug.PixelDebug;
import Rendering.Utils.PixelStats;

extension TemporalHistoryData
{
    void refreshHistory(uint2 pixel)
    {
        if (!kTemporalUpdateForDynamicScene || any(pixel >= params.frameDim)) return;
        printSetPixel(pixel);
        logSetPixel(pixel);

        PackedHitInfo hit = vbuffer[pixel];
        if (hit.x == 0) return;

        var sg = createSampleGenerator(pixel);
        int2 prevPixel;
        PackedHitInfo prevHit;
        if (!findHistoryPixel(pixel, sg, prevPixel, prevHit)) return;
        PathReservoir history = temporalReservoirs[params.getReservoirOffset(prevPixel)];
        if (history.weight == 0.f) return;

#if PG_TEMPORAL_STATS
        InterlockedAdd(pgTemporalCounts[6], 1u);
#endif
        var primary = loadTemporalSurface(hit, gScene.camera.computeRayPinhole(pixel, params.frameDim));
        float survivalJacobian = gPathTracer.traceTemporalUpdate(primary, history);
        TemporalReplayResult result;
        result.incidentR = history.rcVertexIrradiance[0].x;
        result.incidentG = history.rcVertexIrradiance[0].y;
        result.incidentB = history.rcVertexIrradiance[0].z;
        result.packedWi = history.packedRcVertexWi;
        result.flags = history.pathFlags.flags;
        result.lightPdfOrSharcSurvival = history.lightPdfOrSharcSurvival;
#if USE_RUSSIAN_ROULETTE
        result.survivalJacobian = survivalJacobian;
#endif
        temporalReplayResults[replayResultIndex(pixel)] = result;
    }
};

[numthreads(16, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    gPathReusePass.refreshHistory(dispatchThreadId.xy);
}

#include "RTPT.h"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace
{
    constexpr uint32_t kPairingExtent = 256;
    constexpr uint32_t kPairingSlotStride = kPairingExtent * kPairingExtent;
    const std::string kPairingDirectory = "RTPT/PairedReusePattern/neighborCount3-stdev10.6";
}

void RTPT::preparePairedSpatialResources(uint32_t pixelCount)
{
    if (mSpatialNeighborCount == 0)
    {
        mpPairingDeltas.reset();
        mpPairingSizes.reset();
        mpPrecomputedShifts.reset();
        mpSpatialNeighborMask.reset();
        return;
    }

    if (!mpPairingDeltas || !mpPairingSizes)
    {
        std::vector<uint32_t> deltas(kPairingSlotStride * kPairedSpatialNeighborCount);
        std::array<uint32_t, kPairedSpatialNeighborCount> sizes{};
        for (int slot = 0; slot < kPairedSpatialNeighborCount; ++slot)
        {
            const auto path = kPairingDirectory + "/neighbor" + std::to_string(slot) + ".png";
            const auto image = Bitmap::createFromFile(path, true);
            if (!image || image->getFormat() != ResourceFormat::R16Unorm || image->getWidth() == 0 ||
                image->getWidth() > kPairingExtent || image->getHeight() != image->getWidth())
                throw std::runtime_error("Invalid paired-neighbor LUT (expected a square 16-bit grayscale PNG): " + path);

            sizes[slot] = image->getWidth();
            const auto* pixels = reinterpret_cast<const uint16_t*>(image->getData());
            std::copy_n(pixels, sizes[slot] * sizes[slot], deltas.begin() + slot * kPairingSlotStride);
        }
        const auto srv = Resource::BindFlags::ShaderResource;
        mpPairingDeltas = Buffer::createStructured(sizeof(uint32_t), uint32_t(deltas.size()), srv, Buffer::CpuAccess::None, deltas.data(), false);
        mpPairingSizes = Buffer::createStructured(sizeof(uint32_t), uint32_t(sizes.size()), srv, Buffer::CpuAccess::None, sizes.data(), false);
    }

    const auto flags = Resource::BindFlags::ShaderResource | Resource::BindFlags::UnorderedAccess;
    const uint32_t recordCount = pixelCount * kPairedSpatialNeighborCount;
    if (!mpPrecomputedShifts || mpPrecomputedShifts->getElementCount() != recordCount)
        mpPrecomputedShifts = Buffer::createStructured(sizeof(float4), recordCount, flags, Buffer::CpuAccess::None, nullptr, false);
    if (!mpSpatialNeighborMask || mpSpatialNeighborMask->getElementCount() != pixelCount)
        mpSpatialNeighborMask = Buffer::createStructured(sizeof(uint32_t), pixelCount, flags, Buffer::CpuAccess::None, nullptr, false);
}

void RTPT::bindPairedSpatialBuffers(const ShaderVar& root) const
{
    root["pairingDeltaTextures"] = mpPairingDeltas;
    root["pairingDeltaTextureSizes"] = mpPairingSizes;
    root["precomputedShiftBuffer"] = mpPrecomputedShifts;
    root["neighborValidMask"] = mpSpatialNeighborMask;
}

void RTPT::precomputeSpatialShifts(RenderContext* pRenderContext, const RenderData& renderData, const Buffer::SharedPtr& input, int spatialRoundId)
{
    PROFILE("SpatialPrecomputeShiftBuffer");
    const auto root = mpSpatialPrecomputePass->getRootVar();
    const auto var = root["CB"]["gPass"];
    var["params"].setBlob(mParams);
    var["vbuffer"] = renderData["vbuffer"]->asTexture();
    var["outputReservoirs"] = input;
    var["gSpatialRoundId"] = spatialRoundId;
    var["gNumSpatialRounds"] = mNumSpatialRounds;
    var["gFeatureBasedRejection"] = mFeatureBasedRejection;
    bindPairedSpatialBuffers(root);
    root["gScene"] = mpScene->getParameterBlock();
    root["gPathTracer"] = mpPathTracerBlock;
    bindCurrentPGSampling(root["PGGenerateCB"]);
    if (mEnablePG && mPGSpatialStats) root["pgSpatialCounts"] = mpPGSpatialCounts;
    mpPixelStats->prepareProgram(mpSpatialPrecomputePass->getProgram(), root);
    mpPixelDebug->prepareProgram(mpSpatialPrecomputePass->getProgram(), root);
    mpSpatialPrecomputePass->execute(pRenderContext, { mParams.frameDim.x, mParams.frameDim.y, 1u });
}

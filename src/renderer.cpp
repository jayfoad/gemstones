#include "renderer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

struct BloomPC {
    int32_t passMode;
    int32_t outWidth;
    int32_t outHeight;
    float threshold;
};

struct TonemapPC {
    int32_t width;
    int32_t height;
    float exposure;
    float bloomStrength;
};

VkTransformMatrixKHR toVkTransform(const glm::mat4& m) {
    VkTransformMatrixKHR t{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
            t.matrix[row][col] = m[col][row];
        }
    }
    return t;
}

uint32_t divUp(uint32_t n, uint32_t d) {
    return (n + d - 1u) / d;
}

void cmdMemoryBarrier(VkCommandBuffer cmd,
                      VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                      VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;

    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace

Renderer::Renderer(VkContext& ctx, GLFWwindow* window, const Scene& scene, float renderScale,
                   bool vsync)
    : ctx_(ctx), window_(window), requestedRenderScale_(renderScale), vsync_(vsync) {
    VkQueryPoolCreateInfo qpInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = kNumTimestamps * kFramesInFlight;
    VK_CHECK(vkCreateQueryPool(ctx_.device, &qpInfo, nullptr, &queryPool_));

    createSwapchain();
    createStaticGeometryAndBLAS(scene);
    createTLASResources(scene.instances().size());
    createPersistentResources();
    createRenderTargets();
    createPipelines();
    createDescriptorPoolAndSets();
    updateRenderTargetDescriptors();

    // Perform an initial TLAS build for both slots so handles are initialized before first frame
    VkCommandBuffer cmd = ctx_.beginOneTimeCommands();
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        recordTLASBuild(cmd, i, scene);
    }
    ctx_.endOneTimeCommands(cmd);
}

Renderer::~Renderer() {
    waitIdle();

    if (queryPool_ != VK_NULL_HANDLE) vkDestroyQueryPool(ctx_.device, queryPool_, nullptr);
    if (descPool_ != VK_NULL_HANDLE) vkDestroyDescriptorPool(ctx_.device, descPool_, nullptr);

    auto destroyPipe = [&](VkPipeline& p, VkPipelineLayout& l, VkDescriptorSetLayout& d) {
        if (p != VK_NULL_HANDLE) vkDestroyPipeline(ctx_.device, p, nullptr);
        if (l != VK_NULL_HANDLE) vkDestroyPipelineLayout(ctx_.device, l, nullptr);
        if (d != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(ctx_.device, d, nullptr);
        p = VK_NULL_HANDLE;
        l = VK_NULL_HANDLE;
        d = VK_NULL_HANDLE;
    };
    destroyPipe(causticTracePipe_, causticTracePL_, causticTraceDSL_);
    destroyPipe(causticResolvePipe_, causticResolvePL_, causticResolveDSL_);
    destroyPipe(hazeResolvePipe_, hazeResolvePL_, hazeResolveDSL_);
    destroyPipe(hazeMarchPipe_, hazeMarchPL_, hazeMarchDSL_);
    destroyPipe(rtPipe_, rtPL_, rtDSL_);
    destroyPipe(temporalPipe_, temporalPL_, temporalDSL_);
    destroyPipe(bloomPipe_, bloomPL_, bloomDSL_);
    destroyPipe(tonemapPipe_, tonemapPL_, tonemapDSL_);

    ctx_.destroyBuffer(sbtBuffer_);
    destroyRenderTargets();

    if (linearSampler_ != VK_NULL_HANDLE) {
        vkDestroySampler(ctx_.device, linearSampler_, nullptr);
    }
    for (auto& img : causticImgs_) ctx_.destroyImage(img);
    ctx_.destroyBuffer(causticAccumBuffer_);
    ctx_.destroyImage(hazeVolumeImg_);
    ctx_.destroyBuffer(hazeAccumBuffer_);

    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        if (tlas_[i].handle != VK_NULL_HANDLE) {
            ctx_.rt.destroyAccelerationStructure(ctx_.device, tlas_[i].handle, nullptr);
        }
        ctx_.destroyBuffer(tlas_[i].buffer);
        ctx_.destroyBuffer(tlasScratch_[i]);
        ctx_.destroyBuffer(instanceBuffers_[i]);
        ctx_.destroyBuffer(sceneUboBuffers_[i]);
    }

    for (auto& blas : blasList_) {
        if (blas.handle != VK_NULL_HANDLE) {
            ctx_.rt.destroyAccelerationStructure(ctx_.device, blas.handle, nullptr);
        }
        ctx_.destroyBuffer(blas.buffer);
    }
    ctx_.destroyBuffer(vertexBuffer_);
    ctx_.destroyBuffer(indexBuffer_);
    ctx_.destroyBuffer(meshInfoBuffer_);
    ctx_.destroyBuffer(materialBuffer_);
    ctx_.destroyBuffer(analyticPrimBuffer_);
    ctx_.destroyBuffer(aabbBuffer_);

    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        if (imageAvailableSems_[i] != VK_NULL_HANDLE)
            vkDestroySemaphore(ctx_.device, imageAvailableSems_[i], nullptr);
        if (inFlightFences_[i] != VK_NULL_HANDLE)
            vkDestroyFence(ctx_.device, inFlightFences_[i], nullptr);
    }
    for (auto sem : renderFinishedSems_) {
        if (sem != VK_NULL_HANDLE) vkDestroySemaphore(ctx_.device, sem, nullptr);
    }

    destroySwapchain();
}

void Renderer::waitIdle() const {
    if (ctx_.device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx_.device);
    }
}

void Renderer::createSwapchain() {
    VkSurfaceCapabilitiesKHR caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx_.physicalDevice, ctx_.surface, &caps));

    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx_.physicalDevice, ctx_.surface, &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx_.physicalDevice, ctx_.surface, &fmtCount, formats.data());

    VkSurfaceFormatKHR chosenFmt = formats[0];
    for (const auto& f : formats) {
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosenFmt = f;
            break;
        }
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosenFmt = f;
        }
    }

    uint32_t pmCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx_.physicalDevice, ctx_.surface, &pmCount, nullptr);
    std::vector<VkPresentModeKHR> modes(pmCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx_.physicalDevice, ctx_.surface, &pmCount, modes.data());

    // FIFO (vsync) gives evenly paced frames; without vsync prefer mailbox, then immediate
    VkPresentModeKHR chosenMode = VK_PRESENT_MODE_FIFO_KHR;
    if (!vsync_) {
        for (auto wanted : {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_IMMEDIATE_KHR}) {
            if (std::find(modes.begin(), modes.end(), wanted) != modes.end()) {
                chosenMode = wanted;
                break;
            }
        }
    }

    if (caps.currentExtent.width != UINT32_MAX) {
        swapchainExtent_ = caps.currentExtent;
    } else {
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window_, &fbW, &fbH);
        swapchainExtent_.width =
            std::clamp(static_cast<uint32_t>(fbW), caps.minImageExtent.width, caps.maxImageExtent.width);
        swapchainExtent_.height =
            std::clamp(static_cast<uint32_t>(fbH), caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount) {
        imageCount = caps.maxImageCount;
    }

    VkSwapchainCreateInfoKHR scInfo{};
    scInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    scInfo.surface = ctx_.surface;
    scInfo.minImageCount = imageCount;
    scInfo.imageFormat = chosenFmt.format;
    scInfo.imageColorSpace = chosenFmt.colorSpace;
    scInfo.imageExtent = swapchainExtent_;
    scInfo.imageArrayLayers = 1;
    scInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    scInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    scInfo.preTransform = caps.currentTransform;
    scInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    scInfo.presentMode = chosenMode;
    scInfo.clipped = VK_TRUE;

    VK_CHECK(vkCreateSwapchainKHR(ctx_.device, &scInfo, nullptr, &swapchain_));
    swapchainFormat_ = chosenFmt.format;

    // Internal ray-traced resolution: explicit scale, or automatic to stay within the pixel budget
    float scale = requestedRenderScale_;
    if (scale <= 0.0f) {
        const double pixels = static_cast<double>(swapchainExtent_.width) * swapchainExtent_.height;
        scale = static_cast<float>(std::min(1.0, std::sqrt(static_cast<double>(kAutoPixelBudget) / pixels)));
    }
    scale = std::clamp(scale, 0.1f, 1.0f);
    renderExtent_.width = std::max(static_cast<uint32_t>(std::lround(swapchainExtent_.width * scale)), 16u);
    renderExtent_.height = std::max(static_cast<uint32_t>(std::lround(swapchainExtent_.height * scale)), 16u);

    uint32_t scImgCount = 0;
    vkGetSwapchainImagesKHR(ctx_.device, swapchain_, &scImgCount, nullptr);
    swapchainImages_.resize(scImgCount);
    vkGetSwapchainImagesKHR(ctx_.device, swapchain_, &scImgCount, swapchainImages_.data());

    swapchainViews_.resize(scImgCount);
    for (uint32_t i = 0; i < scImgCount; ++i) {
        VkImageViewCreateInfo iv{};
        iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv.image = swapchainImages_[i];
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = swapchainFormat_;
        iv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        iv.subresourceRange.levelCount = 1;
        iv.subresourceRange.layerCount = 1;
        VK_CHECK(vkCreateImageView(ctx_.device, &iv, nullptr, &swapchainViews_[i]));
    }

    // Create 1 renderFinished semaphore per swapchain image (avoids reuse validation warnings)
    for (auto sem : renderFinishedSems_) {
        if (sem != VK_NULL_HANDLE) vkDestroySemaphore(ctx_.device, sem, nullptr);
    }
    renderFinishedSems_.resize(scImgCount);
    VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (uint32_t i = 0; i < scImgCount; ++i) {
        VK_CHECK(vkCreateSemaphore(ctx_.device, &semInfo, nullptr, &renderFinishedSems_[i]));
    }
}

void Renderer::destroySwapchain() {
    for (auto v : swapchainViews_) {
        if (v != VK_NULL_HANDLE) vkDestroyImageView(ctx_.device, v, nullptr);
    }
    swapchainViews_.clear();
    swapchainImages_.clear();
    if (swapchain_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(ctx_.device, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
}

void Renderer::recreateSwapchain() {
    int w = 0, h = 0;
    glfwGetFramebufferSize(window_, &w, &h);
    if (w == 0 || h == 0) return;

    waitIdle();
    destroyRenderTargets();
    destroySwapchain();
    createSwapchain();
    createRenderTargets();
    updateRenderTargetDescriptors();
    framebufferResized_ = false;
}

void Renderer::createStaticGeometryAndBLAS(const Scene& scene) {
    const auto& meshes = scene.meshes();
    const auto& instances = scene.instances();
    const auto& materials = scene.materials();

    // Triangle meshes (the gems) share one vertex and one index buffer. The curved solids have
    // no triangles: their primitives share a buffer of surface parameters for the shaders and
    // a buffer of boxes for the acceleration structure.
    std::vector<Vertex> allVerts;
    std::vector<uint32_t> allIndices;
    std::vector<AnalyticPrim> allPrims;
    std::vector<VkAabbPositionsKHR> allAabbs;
    std::vector<uint32_t> meshVertOffsets(meshes.size());
    std::vector<uint32_t> meshIdxOffsets(meshes.size());
    std::vector<uint32_t> meshPrimOffsets(meshes.size());

    for (size_t i = 0; i < meshes.size(); ++i) {
        meshVertOffsets[i] = static_cast<uint32_t>(allVerts.size());
        meshIdxOffsets[i] = static_cast<uint32_t>(allIndices.size());
        meshPrimOffsets[i] = static_cast<uint32_t>(allPrims.size());
        allVerts.insert(allVerts.end(), meshes[i].vertices.begin(), meshes[i].vertices.end());
        allIndices.insert(allIndices.end(), meshes[i].indices.begin(), meshes[i].indices.end());
        for (const AnalyticPrim& prim : meshes[i].prims) {
            allPrims.push_back(prim);
            allAabbs.push_back({prim.boxMin.x, prim.boxMin.y, prim.boxMin.z,
                                prim.boxMax.x, prim.boxMax.y, prim.boxMax.z});
        }
    }
    if (allVerts.empty() || allPrims.empty()) {
        throw std::runtime_error("The scene needs both triangle meshes and analytic solids.");
    }

    std::vector<GpuMeshInfo> meshInfos(instances.size());
    for (size_t i = 0; i < instances.size(); ++i) {
        const uint32_t mesh = instances[i].meshIndex;
        meshInfos[i] = {
            meshes[mesh].analytic() ? meshPrimOffsets[mesh] : meshVertOffsets[mesh],
            meshIdxOffsets[mesh],
            instances[i].materialId,
            instances[i].flags,
        };
    }

    const VkBufferUsageFlags rtGeoFlags =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

    vertexBuffer_ = ctx_.createDeviceBufferWithData(
        allVerts.data(), allVerts.size() * sizeof(Vertex), rtGeoFlags);
    indexBuffer_ = ctx_.createDeviceBufferWithData(
        allIndices.data(), allIndices.size() * sizeof(uint32_t), rtGeoFlags);
    meshInfoBuffer_ = ctx_.createDeviceBufferWithData(
        meshInfos.data(), meshInfos.size() * sizeof(GpuMeshInfo),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    materialBuffer_ = ctx_.createDeviceBufferWithData(
        materials.data(), materials.size() * sizeof(GpuMaterial),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    analyticPrimBuffer_ = ctx_.createDeviceBufferWithData(
        allPrims.data(), allPrims.size() * sizeof(AnalyticPrim),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    aabbBuffer_ = ctx_.createDeviceBufferWithData(
        allAabbs.data(), allAabbs.size() * sizeof(VkAabbPositionsKHR),
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);

    // Build one hardware BLAS per mesh: of triangles, or of boxes for a curved solid
    blasList_.resize(meshes.size());
    const VkDeviceSize scratchAlign =
        std::max<VkDeviceSize>(ctx_.asProps.minAccelerationStructureScratchOffsetAlignment, 256);

    for (size_t i = 0; i < meshes.size(); ++i) {
        const auto& m = meshes[i];
        uint32_t primCount = 0;

        VkAccelerationStructureGeometryKHR geom{};
        geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        if (m.analytic()) {
            primCount = static_cast<uint32_t>(m.prims.size());

            VkAccelerationStructureGeometryAabbsDataKHR aabbData{};
            aabbData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
            aabbData.data.deviceAddress =
                aabbBuffer_.deviceAddress + meshPrimOffsets[i] * sizeof(VkAabbPositionsKHR);
            aabbData.stride = sizeof(VkAabbPositionsKHR);

            geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
            geom.geometry.aabbs = aabbData;
        } else {
            primCount = static_cast<uint32_t>(m.indices.size() / 3);

            VkAccelerationStructureGeometryTrianglesDataKHR triData{};
            triData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            triData.vertexData.deviceAddress =
                vertexBuffer_.deviceAddress + meshVertOffsets[i] * sizeof(Vertex);
            triData.vertexStride = sizeof(Vertex);
            triData.maxVertex = static_cast<uint32_t>(m.vertices.size()) - 1u;
            triData.indexType = VK_INDEX_TYPE_UINT32;
            triData.indexData.deviceAddress =
                indexBuffer_.deviceAddress + meshIdxOffsets[i] * sizeof(uint32_t);

            geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geom.geometry.triangles = triData;
        }

        VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
        buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        buildInfo.geometryCount = 1;
        buildInfo.pGeometries = &geom;

        VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
        sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        ctx_.rt.getAccelerationStructureBuildSizes(
            ctx_.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &buildInfo, &primCount, &sizeInfo);

        blasList_[i].buffer = ctx_.createBuffer(
            sizeInfo.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);

        VkAccelerationStructureCreateInfoKHR asCreate{};
        asCreate.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        asCreate.buffer = blasList_[i].buffer.buffer;
        asCreate.size = sizeInfo.accelerationStructureSize;
        asCreate.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        VK_CHECK(ctx_.rt.createAccelerationStructure(
            ctx_.device, &asCreate, nullptr, &blasList_[i].handle));

        Buffer scratch = ctx_.createBuffer(
            sizeInfo.buildScratchSize + scratchAlign,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);

        buildInfo.dstAccelerationStructure = blasList_[i].handle;
        buildInfo.scratchData.deviceAddress =
            VkContext::alignUp(scratch.deviceAddress, scratchAlign);

        VkAccelerationStructureBuildRangeInfoKHR rangeInfo{};
        rangeInfo.primitiveCount = primCount;
        const VkAccelerationStructureBuildRangeInfoKHR* pRange = &rangeInfo;

        VkCommandBuffer cmd = ctx_.beginOneTimeCommands();
        ctx_.rt.cmdBuildAccelerationStructures(cmd, 1, &buildInfo, &pRange);
        ctx_.endOneTimeCommands(cmd);

        ctx_.destroyBuffer(scratch);

        VkAccelerationStructureDeviceAddressInfoKHR addrInfo{};
        addrInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        addrInfo.accelerationStructure = blasList_[i].handle;
        blasList_[i].deviceAddress =
            ctx_.rt.getAccelerationStructureDeviceAddress(ctx_.device, &addrInfo);
    }
}

void Renderer::createTLASResources(size_t instanceCount) {
    maxInstances_ = instanceCount;
    const uint32_t count = static_cast<uint32_t>(instanceCount);
    const VkDeviceSize scratchAlign =
        std::max<VkDeviceSize>(ctx_.asProps.minAccelerationStructureScratchOffsetAlignment, 256);

    VkAccelerationStructureGeometryInstancesDataKHR instData{};
    instData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances = instData;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    ctx_.rt.getAccelerationStructureBuildSizes(
        ctx_.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo, &count, &sizeInfo);

    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        instanceBuffers_[i] = ctx_.createBuffer(
            instanceCount * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);

        tlas_[i].buffer = ctx_.createBuffer(
            sizeInfo.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);

        VkAccelerationStructureCreateInfoKHR asCreate{};
        asCreate.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        asCreate.buffer = tlas_[i].buffer.buffer;
        asCreate.size = sizeInfo.accelerationStructureSize;
        asCreate.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        VK_CHECK(ctx_.rt.createAccelerationStructure(
            ctx_.device, &asCreate, nullptr, &tlas_[i].handle));

        tlasScratch_[i] = ctx_.createBuffer(
            sizeInfo.buildScratchSize + scratchAlign,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);

        sceneUboBuffers_[i] = ctx_.createBuffer(
            sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    }
}

void Renderer::createPersistentResources() {
    // Command buffers & per-frame sync
    VkCommandBufferAllocateInfo cbAlloc{};
    cbAlloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbAlloc.commandPool = ctx_.commandPool;
    cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAlloc.commandBufferCount = kFramesInFlight;
    VK_CHECK(vkAllocateCommandBuffers(ctx_.device, &cbAlloc, cmdBuffers_.data()));

    VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        VK_CHECK(vkCreateSemaphore(ctx_.device, &semInfo, nullptr, &imageAvailableSems_[i]));
        VK_CHECK(vkCreateFence(ctx_.device, &fenceInfo, nullptr, &inFlightFences_[i]));
    }

    // Linear clamp-to-edge sampler for caustic map, history, bloom, tonemap
    VkSamplerCreateInfo sampInfo{};
    sampInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampInfo.magFilter = VK_FILTER_LINEAR;
    sampInfo.minFilter = VK_FILTER_LINEAR;
    sampInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK_CHECK(vkCreateSampler(ctx_.device, &sampInfo, nullptr, &linearSampler_));

    // Caustic fixed-point atomic RGB accumulation buffer (3 uint32 per texel)
    causticAccumBuffer_ = ctx_.createBuffer(
        static_cast<VkDeviceSize>(kCausticRes) * kCausticRes * 3 * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);

    // Haze: the same kind of accumulation buffer, one RGB triple per voxel, and the volume
    // texture it is resolved into. The volume stays in GENERAL layout: it is updated in place
    // and sampled every frame.
    hazeAccumBuffer_ = ctx_.createBuffer(
        static_cast<VkDeviceSize>(kHazeResX) * kHazeResY * kHazeResZ * 3 * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    hazeVolumeImg_ = ctx_.createImage(
        kHazeResX, kHazeResY, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, kHazeResZ);

    // Ping-pong Caustic RGBA16F textures
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        causticImgs_[i] = ctx_.createImage(
            kCausticRes, kCausticRes, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        causticLayouts_[i] = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    // Clear both caustic textures to black initially
    VkCommandBuffer cmd = ctx_.beginOneTimeCommands();
    VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        ctx_.transitionImage(cmd, causticImgs_[i].image,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, causticImgs_[i].image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
        ctx_.transitionImage(cmd, causticImgs_[i].image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                             VK_ACCESS_2_SHADER_READ_BIT);
        causticLayouts_[i] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    vkCmdFillBuffer(cmd, hazeAccumBuffer_.buffer, 0, VK_WHOLE_SIZE, 0);
    ctx_.transitionImage(cmd, hazeVolumeImg_.image,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    vkCmdClearColorImage(cmd, hazeVolumeImg_.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
    ctx_.transitionImage(cmd, hazeVolumeImg_.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    ctx_.endOneTimeCommands(cmd);
}

void Renderer::createRenderTargets() {
    const uint32_t w = renderExtent_.width;
    const uint32_t h = renderExtent_.height;
    const uint32_t hw = std::max(w / 2u, 1u);
    const uint32_t hh = std::max(h / 2u, 1u);

    rawHdrImg_ = ctx_.createImage(
        w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    gbufMetaImg_ = ctx_.createImage(
        w, h, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT);

    // Both stay in GENERAL layout: each is written by one compute pass and read by the next
    hazeImg_ = ctx_.createImage(
        hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
    compositeImg_ = ctx_.createImage(
        w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        historyImgs_[i] = ctx_.createImage(
            w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        historyLayouts_[i] = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    bloomAImg_ = ctx_.createImage(
        hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    bloomBImg_ = ctx_.createImage(
        hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    glareImg_ = ctx_.createImage(
        hw, hh, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    // The tone-mapped image is produced at window resolution
    finalImg_ = ctx_.createImage(
        swapchainExtent_.width, swapchainExtent_.height, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    finalImgLayout_ = VK_IMAGE_LAYOUT_UNDEFINED;

    // Initialize history images to black & SHADER_READ_ONLY_OPTIMAL, raw/meta to GENERAL
    VkCommandBuffer cmd = ctx_.beginOneTimeCommands();
    VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        ctx_.transitionImage(cmd, historyImgs_[i].image,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdClearColorImage(cmd, historyImgs_[i].image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
        ctx_.transitionImage(cmd, historyImgs_[i].image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
        historyLayouts_[i] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    ctx_.transitionImage(cmd, rawHdrImg_.image,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    for (VkImage image : {gbufMetaImg_.image, hazeImg_.image, compositeImg_.image}) {
        ctx_.transitionImage(cmd, image,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                             VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    }
    ctx_.endOneTimeCommands(cmd);
    hasRenderedFrame_ = false;
}

void Renderer::destroyRenderTargets() {
    ctx_.destroyImage(rawHdrImg_);
    ctx_.destroyImage(gbufMetaImg_);
    ctx_.destroyImage(hazeImg_);
    ctx_.destroyImage(compositeImg_);
    for (auto& h : historyImgs_) ctx_.destroyImage(h);
    ctx_.destroyImage(bloomAImg_);
    ctx_.destroyImage(bloomBImg_);
    ctx_.destroyImage(glareImg_);
    ctx_.destroyImage(finalImg_);
}

void Renderer::createPipelines() {
    const std::string shaderDir = SHADER_DIR;

    auto makeBinding = [](uint32_t binding, VkDescriptorType type, VkShaderStageFlags stages) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = binding;
        b.descriptorType = type;
        b.descriptorCount = 1;
        b.stageFlags = stages;
        return b;
    };

    auto makeDSL = [&](const std::vector<VkDescriptorSetLayoutBinding>& bindings) {
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(ctx_.device, &info, nullptr, &dsl));
        return dsl;
    };

    auto makeComputePipe = [&](const std::string& spv, VkDescriptorSetLayout dsl,
                               uint32_t pushConstSize, VkPipelineLayout& outPL,
                               VkPipeline& outPipe) {
        VkPushConstantRange pcRange{};
        pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcRange.offset = 0;
        pcRange.size = pushConstSize;

        VkPipelineLayoutCreateInfo plInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &dsl;
        if (pushConstSize > 0) {
            plInfo.pushConstantRangeCount = 1;
            plInfo.pPushConstantRanges = &pcRange;
        }
        VK_CHECK(vkCreatePipelineLayout(ctx_.device, &plInfo, nullptr, &outPL));

        VkShaderModule mod = ctx_.loadShaderModule(shaderDir + "/" + spv);
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = outPL;
        VK_CHECK(vkCreateComputePipelines(ctx_.device, VK_NULL_HANDLE, 1, &ci, nullptr, &outPipe));
        vkDestroyShaderModule(ctx_.device, mod, nullptr);
    };

    // 1. Caustic Trace (Compute + RayQuery)
    causticTraceDSL_ = makeDSL({
        makeBinding(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
    });
    makeComputePipe("caustic_trace.comp.spv", causticTraceDSL_, 0, causticTracePL_, causticTracePipe_);

    // 2. Caustic Resolve (Compute)
    causticResolveDSL_ = makeDSL({
        makeBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
    });
    makeComputePipe("caustic_resolve.comp.spv", causticResolveDSL_, 0, causticResolvePL_, causticResolvePipe_);

    // 2b. Haze Resolve and Haze March (Compute)
    hazeResolveDSL_ = makeDSL({
        makeBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
    });
    makeComputePipe("haze_resolve.comp.spv", hazeResolveDSL_, 0, hazeResolvePL_, hazeResolvePipe_);

    hazeMarchDSL_ = makeDSL({
        makeBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
    });
    makeComputePipe("haze_march.comp.spv", hazeMarchDSL_, 0, hazeMarchPL_, hazeMarchPipe_);

    // 3. Main Hardware Ray Tracing Pipeline: raygen, miss, and two kinds of hit. Triangles
    //    (the gems) are intersected by the hardware and need only a closest-hit shader. The
    //    curved solids are boxes to the hardware; an intersection shader finds the exact
    //    surface inside a box, and they have a closest-hit shader of their own.
    const VkShaderStageFlags rtAll =
        VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
        VK_SHADER_STAGE_MISS_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
    rtDSL_ = makeDSL({
        makeBinding(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, rtAll),
        makeBinding(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, rtAll),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, rtAll),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, rtAll),
        makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, rtAll),
        makeBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, rtAll),
        makeBinding(6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        makeBinding(7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        makeBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_RAYGEN_BIT_KHR),
        makeBinding(9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR),
    });

    VkPipelineLayoutCreateInfo rtPLInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    rtPLInfo.setLayoutCount = 1;
    rtPLInfo.pSetLayouts = &rtDSL_;
    VK_CHECK(vkCreatePipelineLayout(ctx_.device, &rtPLInfo, nullptr, &rtPL_));

    VkShaderModule rgenMod = ctx_.loadShaderModule(shaderDir + "/raygen.rgen.spv");
    VkShaderModule rmissMod = ctx_.loadShaderModule(shaderDir + "/miss.rmiss.spv");
    VkShaderModule rchitMod = ctx_.loadShaderModule(shaderDir + "/closesthit.rchit.spv");
    VkShaderModule rchitAnalyticMod =
        ctx_.loadShaderModule(shaderDir + "/closesthit_analytic.rchit.spv");
    VkShaderModule rintMod = ctx_.loadShaderModule(shaderDir + "/intersection.rint.spv");

    auto makeStage = [](VkShaderStageFlagBits stage, VkShaderModule mod) {
        return VkPipelineShaderStageCreateInfo{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, stage, mod, "main",
            nullptr};
    };
    const std::array<VkPipelineShaderStageCreateInfo, 5> stages{
        makeStage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, rgenMod),
        makeStage(VK_SHADER_STAGE_MISS_BIT_KHR, rmissMod),
        makeStage(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, rchitMod),
        makeStage(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, rchitAnalyticMod),
        makeStage(VK_SHADER_STAGE_INTERSECTION_BIT_KHR, rintMod),
    };

    auto makeGroup = [](VkRayTracingShaderGroupTypeKHR type, uint32_t general, uint32_t closestHit,
                        uint32_t intersection) {
        VkRayTracingShaderGroupCreateInfoKHR group{};
        group.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
        group.type = type;
        group.generalShader = general;
        group.closestHitShader = closestHit;
        group.anyHitShader = VK_SHADER_UNUSED_KHR;
        group.intersectionShader = intersection;
        return group;
    };
    // The numbers are indices into `stages`. The order of the two hit groups is the order of
    // their records in the shader binding table: see kSbtHitTriangles and kSbtHitAnalytic.
    const std::array<VkRayTracingShaderGroupCreateInfoKHR, 4> groups{
        makeGroup(VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0, VK_SHADER_UNUSED_KHR,
                  VK_SHADER_UNUSED_KHR), // raygen
        makeGroup(VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 1, VK_SHADER_UNUSED_KHR,
                  VK_SHADER_UNUSED_KHR), // miss
        makeGroup(VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR,
                  2, VK_SHADER_UNUSED_KHR), // hit on a triangle mesh
        makeGroup(VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR, VK_SHADER_UNUSED_KHR,
                  3, 4), // hit on a curved solid
    };

    VkRayTracingPipelineCreateInfoKHR rtPipeInfo{};
    rtPipeInfo.sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR;
    rtPipeInfo.stageCount = static_cast<uint32_t>(stages.size());
    rtPipeInfo.pStages = stages.data();
    rtPipeInfo.groupCount = static_cast<uint32_t>(groups.size());
    rtPipeInfo.pGroups = groups.data();
    rtPipeInfo.maxPipelineRayRecursionDepth = 1; // iterative path tracing in raygen -> max occupancy!
    rtPipeInfo.layout = rtPL_;

    VK_CHECK(ctx_.rt.createRayTracingPipelines(
        ctx_.device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &rtPipeInfo, nullptr, &rtPipe_));

    vkDestroyShaderModule(ctx_.device, rgenMod, nullptr);
    vkDestroyShaderModule(ctx_.device, rmissMod, nullptr);
    vkDestroyShaderModule(ctx_.device, rchitMod, nullptr);
    vkDestroyShaderModule(ctx_.device, rchitAnalyticMod, nullptr);
    vkDestroyShaderModule(ctx_.device, rintMod, nullptr);

    // Build Shader Binding Table (SBT)
    const uint32_t handleSize = ctx_.rtProps.shaderGroupHandleSize;
    const uint32_t handleAlign = ctx_.rtProps.shaderGroupHandleAlignment;
    const uint32_t baseAlign = ctx_.rtProps.shaderGroupBaseAlignment;
    const uint32_t handleSizeAligned = static_cast<uint32_t>(VkContext::alignUp(handleSize, handleAlign));

    const VkDeviceSize rgenSize = VkContext::alignUp(handleSizeAligned, baseAlign);
    const VkDeviceSize missSize = VkContext::alignUp(handleSizeAligned, baseAlign);
    const VkDeviceSize hitSize = VkContext::alignUp(2 * handleSizeAligned, baseAlign);
    const VkDeviceSize totalSbtSize = rgenSize + missSize + hitSize;

    const uint32_t groupCount = static_cast<uint32_t>(groups.size());
    std::vector<uint8_t> handles(groupCount * handleSize);
    VK_CHECK(ctx_.rt.getRayTracingShaderGroupHandles(
        ctx_.device, rtPipe_, 0, groupCount, handles.size(), handles.data()));

    // Two hit records: an instance picks its own with instanceShaderBindingTableRecordOffset
    std::vector<uint8_t> sbtData(totalSbtSize, 0);
    std::memcpy(sbtData.data() + 0, handles.data() + 0 * handleSize, handleSize);
    std::memcpy(sbtData.data() + rgenSize, handles.data() + 1 * handleSize, handleSize);
    std::memcpy(sbtData.data() + rgenSize + missSize + kSbtHitTriangles * handleSizeAligned,
                handles.data() + 2 * handleSize, handleSize);
    std::memcpy(sbtData.data() + rgenSize + missSize + kSbtHitAnalytic * handleSizeAligned,
                handles.data() + 3 * handleSize, handleSize);

    sbtBuffer_ = ctx_.createDeviceBufferWithData(
        sbtData.data(), totalSbtSize,
        VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);

    sbtRaygen_ = {sbtBuffer_.deviceAddress, rgenSize, rgenSize};
    sbtMiss_ = {sbtBuffer_.deviceAddress + rgenSize, handleSizeAligned, missSize};
    sbtHit_ = {sbtBuffer_.deviceAddress + rgenSize + missSize, handleSizeAligned, hitSize};
    sbtCallable_ = {0, 0, 0};

    // 4. Temporal Stabilization
    temporalDSL_ = makeDSL({
        makeBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
    });
    makeComputePipe("temporal.comp.spv", temporalDSL_, 0, temporalPL_, temporalPipe_);

    // 5. Bloom & Star-Glare
    bloomDSL_ = makeDSL({
        makeBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
    });
    makeComputePipe("bloom.comp.spv", bloomDSL_, sizeof(BloomPC), bloomPL_, bloomPipe_);

    // 6. Tone Mapping
    tonemapDSL_ = makeDSL({
        makeBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
    });
    makeComputePipe("tonemap.comp.spv", tonemapDSL_, sizeof(TonemapPC), tonemapPL_, tonemapPipe_);
}

void Renderer::createDescriptorPoolAndSets() {
    std::array<VkDescriptorPoolSize, 5> poolSizes{{
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 8},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 24},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 48},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 48},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 48},
    }};

    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 48;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    VK_CHECK(vkCreateDescriptorPool(ctx_.device, &poolInfo, nullptr, &descPool_));

    auto allocSet = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descPool_;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(ctx_.device, &ai, &ds));
        return ds;
    };

    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        causticTraceDS_[i] = allocSet(causticTraceDSL_);
        causticResolveDS_[i] = allocSet(causticResolveDSL_);
        hazeResolveDS_[i] = allocSet(hazeResolveDSL_);
        hazeMarchDS_[i] = allocSet(hazeMarchDSL_);
        rtDS_[i] = allocSet(rtDSL_);
        temporalDS_[i] = allocSet(temporalDSL_);
        bloomExtractDS_[i] = allocSet(bloomDSL_);
        bloomGlareDS_[i] = allocSet(bloomDSL_);
        tonemapDS_[i] = allocSet(tonemapDSL_);
    }
    bloomBlurHDS_ = allocSet(bloomDSL_);
    bloomBlurVDS_ = allocSet(bloomDSL_);

    // Write static & persistent bindings (causticTrace + causticResolve)
    for (uint32_t curr = 0; curr < kFramesInFlight; ++curr) {
        uint32_t prev = 1u - curr;

        VkWriteDescriptorSetAccelerationStructureKHR asWrite{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asWrite.accelerationStructureCount = 1;
        asWrite.pAccelerationStructures = &tlas_[curr].handle;

        VkDescriptorBufferInfo uboInfo{sceneUboBuffers_[curr].buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo vBufInfo{vertexBuffer_.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo iBufInfo{indexBuffer_.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo mInfoBuf{meshInfoBuffer_.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo matBuf{materialBuffer_.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo cAccumInfo{causticAccumBuffer_.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo hAccumInfo{hazeAccumBuffer_.buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo primBuf{analyticPrimBuffer_.buffer, 0, VK_WHOLE_SIZE};

        std::array<VkWriteDescriptorSet, 9> ctWrites{};
        ctWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asWrite, causticTraceDS_[curr], 0, 0, 1,
                       VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr};
        ctWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticTraceDS_[curr], 1, 0, 1,
                       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
        ctWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticTraceDS_[curr], 2, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &vBufInfo, nullptr};
        ctWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticTraceDS_[curr], 3, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &iBufInfo, nullptr};
        ctWrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticTraceDS_[curr], 4, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mInfoBuf, nullptr};
        ctWrites[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticTraceDS_[curr], 5, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &matBuf, nullptr};
        ctWrites[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticTraceDS_[curr], 6, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cAccumInfo, nullptr};
        ctWrites[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticTraceDS_[curr], 7, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hAccumInfo, nullptr};
        ctWrites[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticTraceDS_[curr], 8, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &primBuf, nullptr};
        vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(ctWrites.size()), ctWrites.data(), 0, nullptr);

        VkDescriptorImageInfo hazeVolStor{VK_NULL_HANDLE, hazeVolumeImg_.view, VK_IMAGE_LAYOUT_GENERAL};
        std::array<VkWriteDescriptorSet, 3> hrWrites{};
        hrWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, hazeResolveDS_[curr], 0, 0, 1,
                       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
        hrWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, hazeResolveDS_[curr], 1, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hAccumInfo, nullptr};
        hrWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, hazeResolveDS_[curr], 2, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &hazeVolStor, nullptr, nullptr};
        vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(hrWrites.size()), hrWrites.data(), 0, nullptr);

        VkDescriptorImageInfo prevCImg{VK_NULL_HANDLE, causticImgs_[prev].view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorImageInfo currCImg{VK_NULL_HANDLE, causticImgs_[curr].view, VK_IMAGE_LAYOUT_GENERAL};
        std::array<VkWriteDescriptorSet, 4> crWrites{};
        crWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticResolveDS_[curr], 0, 0, 1,
                       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
        crWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticResolveDS_[curr], 1, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cAccumInfo, nullptr};
        crWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticResolveDS_[curr], 2, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &prevCImg, nullptr, nullptr};
        crWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, causticResolveDS_[curr], 3, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &currCImg, nullptr, nullptr};
        vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(crWrites.size()), crWrites.data(), 0, nullptr);
    }
}

void Renderer::updateRenderTargetDescriptors() {
    VkDescriptorBufferInfo vBufInfo{vertexBuffer_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo iBufInfo{indexBuffer_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo mInfoBuf{meshInfoBuffer_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo matBuf{materialBuffer_.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo primBuf{analyticPrimBuffer_.buffer, 0, VK_WHOLE_SIZE};

    VkDescriptorImageInfo rawHdrInfo{VK_NULL_HANDLE, rawHdrImg_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo gbufInfo{VK_NULL_HANDLE, gbufMetaImg_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo bloomAStor{VK_NULL_HANDLE, bloomAImg_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo bloomASamp{linearSampler_, bloomAImg_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo bloomBStor{VK_NULL_HANDLE, bloomBImg_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo bloomBSamp{linearSampler_, bloomBImg_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo glareStor{VK_NULL_HANDLE, glareImg_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo glareSamp{linearSampler_, glareImg_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo finalStor{VK_NULL_HANDLE, finalImg_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo hazeStor{VK_NULL_HANDLE, hazeImg_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo hazeVolSamp{linearSampler_, hazeVolumeImg_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo compositeStor{VK_NULL_HANDLE, compositeImg_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo compositeSamp{linearSampler_, compositeImg_.view, VK_IMAGE_LAYOUT_GENERAL};

    for (uint32_t curr = 0; curr < kFramesInFlight; ++curr) {
        uint32_t prev = 1u - curr;

        VkWriteDescriptorSetAccelerationStructureKHR asWrite{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asWrite.accelerationStructureCount = 1;
        asWrite.pAccelerationStructures = &tlas_[curr].handle;

        VkDescriptorBufferInfo uboInfo{sceneUboBuffers_[curr].buffer, 0, VK_WHOLE_SIZE};
        VkDescriptorImageInfo causticSamp{linearSampler_, causticImgs_[curr].view,
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo prevHistSamp{linearSampler_, historyImgs_[prev].view,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo currHistStor{VK_NULL_HANDLE, historyImgs_[curr].view,
                                           VK_IMAGE_LAYOUT_GENERAL};

        // Main RT DS
        std::array<VkWriteDescriptorSet, 10> rtWrites{};
        rtWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asWrite, rtDS_[curr], 0, 0, 1,
                       VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr};
        rtWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtDS_[curr], 1, 0, 1,
                       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
        rtWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtDS_[curr], 2, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &vBufInfo, nullptr};
        rtWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtDS_[curr], 3, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &iBufInfo, nullptr};
        rtWrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtDS_[curr], 4, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &mInfoBuf, nullptr};
        rtWrites[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtDS_[curr], 5, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &matBuf, nullptr};
        rtWrites[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtDS_[curr], 6, 0, 1,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &causticSamp, nullptr, nullptr};
        rtWrites[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtDS_[curr], 7, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &rawHdrInfo, nullptr, nullptr};
        rtWrites[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtDS_[curr], 8, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &gbufInfo, nullptr, nullptr};
        rtWrites[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, rtDS_[curr], 9, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &primBuf, nullptr};
        vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(rtWrites.size()), rtWrites.data(), 0, nullptr);

        // Haze March DS
        std::array<VkWriteDescriptorSet, 4> hmWrites{};
        hmWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, hazeMarchDS_[curr], 0, 0, 1,
                       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
        hmWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, hazeMarchDS_[curr], 1, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &gbufInfo, nullptr, nullptr};
        hmWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, hazeMarchDS_[curr], 2, 0, 1,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &hazeVolSamp, nullptr, nullptr};
        hmWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, hazeMarchDS_[curr], 3, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &hazeStor, nullptr, nullptr};
        vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(hmWrites.size()), hmWrites.data(), 0, nullptr);

        // Temporal DS
        std::array<VkWriteDescriptorSet, 7> tWrites{};
        tWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, temporalDS_[curr], 0, 0, 1,
                      VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr};
        tWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, temporalDS_[curr], 1, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &rawHdrInfo, nullptr, nullptr};
        tWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, temporalDS_[curr], 2, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &gbufInfo, nullptr, nullptr};
        tWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, temporalDS_[curr], 3, 0, 1,
                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &prevHistSamp, nullptr, nullptr};
        tWrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, temporalDS_[curr], 4, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &currHistStor, nullptr, nullptr};
        tWrites[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, temporalDS_[curr], 5, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &hazeStor, nullptr, nullptr};
        tWrites[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, temporalDS_[curr], 6, 0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &compositeStor, nullptr, nullptr};
        vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(tWrites.size()), tWrites.data(), 0, nullptr);

        // Bloom Extract DS (composite -> bloomA)
        std::array<VkWriteDescriptorSet, 2> beWrites{};
        beWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bloomExtractDS_[curr], 0, 0, 1,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &compositeSamp, nullptr, nullptr};
        beWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bloomExtractDS_[curr], 1, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &bloomAStor, nullptr, nullptr};
        vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(beWrites.size()), beWrites.data(), 0, nullptr);

        // Glare DS (composite -> glareImg)
        std::array<VkWriteDescriptorSet, 2> glWrites{};
        glWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bloomGlareDS_[curr], 0, 0, 1,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &compositeSamp, nullptr, nullptr};
        glWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bloomGlareDS_[curr], 1, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &glareStor, nullptr, nullptr};
        vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(glWrites.size()), glWrites.data(), 0, nullptr);

        // Tonemap DS
        std::array<VkWriteDescriptorSet, 4> tmWrites{};
        tmWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tonemapDS_[curr], 0, 0, 1,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &compositeSamp, nullptr, nullptr};
        tmWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tonemapDS_[curr], 1, 0, 1,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bloomASamp, nullptr, nullptr};
        tmWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tonemapDS_[curr], 2, 0, 1,
                       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &glareSamp, nullptr, nullptr};
        tmWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, tonemapDS_[curr], 3, 0, 1,
                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &finalStor, nullptr, nullptr};
        vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(tmWrites.size()), tmWrites.data(), 0, nullptr);
    }

    // Blur H (bloomA -> bloomB) & Blur V (bloomB -> bloomA)
    std::array<VkWriteDescriptorSet, 4> blurWrites{};
    blurWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bloomBlurHDS_, 0, 0, 1,
                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bloomASamp, nullptr, nullptr};
    blurWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bloomBlurHDS_, 1, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &bloomBStor, nullptr, nullptr};
    blurWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bloomBlurVDS_, 0, 0, 1,
                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bloomBSamp, nullptr, nullptr};
    blurWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, bloomBlurVDS_, 1, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &bloomAStor, nullptr, nullptr};
    vkUpdateDescriptorSets(ctx_.device, static_cast<uint32_t>(blurWrites.size()), blurWrites.data(), 0, nullptr);
}

void Renderer::recordTLASBuild(VkCommandBuffer cmd, uint32_t slot, const Scene& scene) {
    const auto& instances = scene.instances();
    auto* gpuInsts = static_cast<VkAccelerationStructureInstanceKHR*>(instanceBuffers_[slot].mapped);

    for (size_t i = 0; i < instances.size(); ++i) {
        VkAccelerationStructureInstanceKHR inst{};
        inst.transform = toVkTransform(instances[i].transform);
        inst.instanceCustomIndex = static_cast<uint32_t>(i);
        const bool analytic = scene.meshes()[instances[i].meshIndex].analytic();
        inst.mask = analytic ? kMaskSolids : kMaskTriangles;
        inst.instanceShaderBindingTableRecordOffset = analytic ? kSbtHitAnalytic : kSbtHitTriangles;
        inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst.accelerationStructureReference = blasList_[instances[i].meshIndex].deviceAddress;
        gpuInsts[i] = inst;
    }

    const VkDeviceSize scratchAlign =
        std::max<VkDeviceSize>(ctx_.asProps.minAccelerationStructureScratchOffsetAlignment, 256);

    VkAccelerationStructureGeometryInstancesDataKHR instData{};
    instData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    instData.arrayOfPointers = VK_FALSE;
    instData.data.deviceAddress = instanceBuffers_[slot].deviceAddress;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances = instData;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.dstAccelerationStructure = tlas_[slot].handle;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geom;
    buildInfo.scratchData.deviceAddress =
        VkContext::alignUp(tlasScratch_[slot].deviceAddress, scratchAlign);

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = static_cast<uint32_t>(instances.size());
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    ctx_.rt.cmdBuildAccelerationStructures(cmd, 1, &buildInfo, &pRange);
}

bool Renderer::renderFrame(const Scene& scene, uint32_t frameIndex) {
    if (framebufferResized_) {
        recreateSwapchain();
    }
    if (swapchainExtent_.width == 0 || swapchainExtent_.height == 0) {
        return false;
    }

    const uint32_t curr = frameIndex % kFramesInFlight;
    const uint32_t prev = 1u - curr;

    VK_CHECK(vkWaitForFences(ctx_.device, 1, &inFlightFences_[curr], VK_TRUE, UINT64_MAX));
    collectTimestamps(curr);

    uint32_t imageIndex = 0;
    VkResult acqRes = vkAcquireNextImageKHR(
        ctx_.device, swapchain_, UINT64_MAX, imageAvailableSems_[curr], VK_NULL_HANDLE, &imageIndex);
    if (acqRes == VK_ERROR_OUT_OF_DATE_KHR) {
        recreateSwapchain();
        return false;
    } else if (acqRes != VK_SUCCESS && acqRes != VK_SUBOPTIMAL_KHR) {
        throw std::runtime_error("vkAcquireNextImageKHR failed.");
    }

    VK_CHECK(vkResetFences(ctx_.device, 1, &inFlightFences_[curr]));

    // Upload current frame UBO
    std::memcpy(sceneUboBuffers_[curr].mapped, &scene.ubo(), sizeof(SceneUBO));

    VkCommandBuffer cmd = cmdBuffers_[curr];
    VK_CHECK(vkResetCommandBuffer(cmd, 0));

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

    const uint32_t w = renderExtent_.width;
    const uint32_t h = renderExtent_.height;
    const uint32_t hw = std::max(w / 2u, 1u);
    const uint32_t hh = std::max(h / 2u, 1u);

    const uint32_t q0 = curr * kNumTimestamps;
    uint32_t qNext = q0;
    auto stamp = [&]() {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queryPool_, qNext++);
    };
    vkCmdResetQueryPool(cmd, queryPool_, q0, kNumTimestamps);
    stamp(); // 0: frame start

    // --- 0. Rebuild TLAS + Clear Caustic Accumulation Buffer ---
    recordTLASBuild(cmd, curr, scene);
    vkCmdFillBuffer(cmd, causticAccumBuffer_.buffer, 0, VK_WHOLE_SIZE, 0);
    // (the haze accumulation buffer is cleared by the haze resolve pass as it reads it)

    cmdMemoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    stamp(); // 1: TLAS build + clear done

    // --- 1. Real-Time Spectral Caustic Photon Tracing (RayQuery Compute) ---
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, causticTracePipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, causticTracePL_,
                            0, 1, &causticTraceDS_[curr], 0, nullptr);
    vkCmdDispatch(cmd, (kBeamPhotons + kCausticPhotons) / 256u, 1, 1);

    stamp(); // 2: photon tracing done

    // --- 2. Caustic Spatial Filtering & Temporal Resolve ---
    cmdMemoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    ctx_.transitionImage(cmd, causticImgs_[prev].image,
                         causticLayouts_[prev], VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    causticLayouts_[prev] = VK_IMAGE_LAYOUT_GENERAL;

    ctx_.transitionImage(cmd, causticImgs_[curr].image,
                         causticLayouts_[curr], VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    causticLayouts_[curr] = VK_IMAGE_LAYOUT_GENERAL;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, causticResolvePipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, causticResolvePL_,
                            0, 1, &causticResolveDS_[curr], 0, nullptr);
    vkCmdDispatch(cmd, divUp(kCausticRes, 16u), divUp(kCausticRes, 16u), 1);

    ctx_.transitionImage(cmd, causticImgs_[curr].image,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    causticLayouts_[curr] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    // --- 2b. Haze Resolve: photon deposits -> fluence volume, blended in place ---
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hazeResolvePipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hazeResolvePL_,
                            0, 1, &hazeResolveDS_[curr], 0, nullptr);
    vkCmdDispatch(cmd, divUp(kHazeResX, 4u), divUp(kHazeResY, 4u), divUp(kHazeResZ, 4u));

    stamp(); // 3: caustic + haze resolve done

    // --- 3. Main Hardware Ray Tracing Pass (VK_KHR_ray_tracing_pipeline) ---
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtPipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtPL_,
                            0, 1, &rtDS_[curr], 0, nullptr);
    ctx_.rt.cmdTraceRays(cmd, &sbtRaygen_, &sbtMiss_, &sbtHit_, &sbtCallable_, w, h, 1);

    stamp(); // 4: path tracing done

    // --- 3b. Haze March (half-res): light scattered towards the camera in front of each pixel ---
    // Makes the path tracer's outputs and the haze volume visible to the compute passes below
    cmdMemoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hazeMarchPipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hazeMarchPL_,
                            0, 1, &hazeMarchDS_[curr], 0, nullptr);
    vkCmdDispatch(cmd, divUp(hw, 8u), divUp(hh, 8u), 1);

    stamp(); // 5: haze march done

    // --- 4. Motion-Reprojected Temporal Stabilization ---
    cmdMemoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    if (historyLayouts_[prev] != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        ctx_.transitionImage(cmd, historyImgs_[prev].image,
                             historyLayouts_[prev], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        historyLayouts_[prev] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    ctx_.transitionImage(cmd, historyImgs_[curr].image,
                         historyLayouts_[curr], VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    historyLayouts_[curr] = VK_IMAGE_LAYOUT_GENERAL;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, temporalPipe_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, temporalPL_,
                            0, 1, &temporalDS_[curr], 0, nullptr);
    vkCmdDispatch(cmd, divUp(w, 16u), divUp(h, 16u), 1);

    ctx_.transitionImage(cmd, historyImgs_[curr].image,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    historyLayouts_[curr] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    // The composite image the temporal pass wrote is sampled by bloom and tone mapping
    cmdMemoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    stamp(); // 6: temporal done

    // --- 5. Half-Res HDR Bloom & 6-Point Optical Diamond Star Glare ---
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPipe_);

    // 5a. Bright-pass extract (composite -> bloomA)
    ctx_.transitionImage(cmd, bloomAImg_.image,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    BloomPC bpc{0, static_cast<int32_t>(hw), static_cast<int32_t>(hh), 1.35f};
    vkCmdPushConstants(cmd, bloomPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BloomPC), &bpc);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPL_,
                            0, 1, &bloomExtractDS_[curr], 0, nullptr);
    vkCmdDispatch(cmd, divUp(hw, 16u), divUp(hh, 16u), 1);

    // 5b. Horizontal Gaussian blur (bloomA -> bloomB)
    ctx_.transitionImage(cmd, bloomAImg_.image,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    ctx_.transitionImage(cmd, bloomBImg_.image,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    bpc.passMode = 1;
    vkCmdPushConstants(cmd, bloomPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BloomPC), &bpc);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPL_,
                            0, 1, &bloomBlurHDS_, 0, nullptr);
    vkCmdDispatch(cmd, divUp(hw, 16u), divUp(hh, 16u), 1);

    // 5c. Vertical Gaussian blur (bloomB -> bloomA)
    ctx_.transitionImage(cmd, bloomBImg_.image,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    ctx_.transitionImage(cmd, bloomAImg_.image,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    bpc.passMode = 2;
    vkCmdPushConstants(cmd, bloomPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BloomPC), &bpc);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPL_,
                            0, 1, &bloomBlurVDS_, 0, nullptr);
    vkCmdDispatch(cmd, divUp(hw, 16u), divUp(hh, 16u), 1);

    ctx_.transitionImage(cmd, bloomAImg_.image,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // 5d. 6-point optical diffraction star-glare (composite -> glareImg)
    ctx_.transitionImage(cmd, glareImg_.image,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    bpc.passMode = 3;
    vkCmdPushConstants(cmd, bloomPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BloomPC), &bpc);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloomPL_,
                            0, 1, &bloomGlareDS_[curr], 0, nullptr);
    vkCmdDispatch(cmd, divUp(hw, 16u), divUp(hh, 16u), 1);

    ctx_.transitionImage(cmd, glareImg_.image,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    stamp(); // 7: bloom + glare done

    // --- 6. ACES Filmic Tone Mapping + Dithering ---
    ctx_.transitionImage(cmd, finalImg_.image,
                         finalImgLayout_, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    finalImgLayout_ = VK_IMAGE_LAYOUT_GENERAL;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tonemapPipe_);
    const uint32_t outW = swapchainExtent_.width;
    const uint32_t outH = swapchainExtent_.height;
    TonemapPC tmpc{static_cast<int32_t>(outW), static_cast<int32_t>(outH), 1.18f, 0.28f};
    vkCmdPushConstants(cmd, tonemapPL_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TonemapPC), &tmpc);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tonemapPL_,
                            0, 1, &tonemapDS_[curr], 0, nullptr);
    vkCmdDispatch(cmd, divUp(outW, 16u), divUp(outH, 16u), 1);

    // --- 7. Blit final sRGB image to Swapchain ---
    ctx_.transitionImage(cmd, finalImg_.image,
                         VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    finalImgLayout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    VkImage scImg = swapchainImages_[imageIndex];
    ctx_.transitionImage(cmd, scImg,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {static_cast<int32_t>(outW), static_cast<int32_t>(outH), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {static_cast<int32_t>(outW), static_cast<int32_t>(outH), 1};
    vkCmdBlitImage(cmd,
                   finalImg_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   scImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &blit, VK_FILTER_NEAREST);
    stamp(); // 8: tonemap + blit done

    ctx_.transitionImage(cmd, scImg,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);

    VK_CHECK(vkEndCommandBuffer(cmd));

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.waitSemaphoreCount = 1;
    submitInfo.pWaitSemaphores = &imageAvailableSems_[curr];
    submitInfo.pWaitDstStageMask = &waitStage;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;
    submitInfo.signalSemaphoreCount = 1;
    submitInfo.pSignalSemaphores = &renderFinishedSems_[imageIndex];

    VK_CHECK(vkQueueSubmit(ctx_.graphicsQueue, 1, &submitInfo, inFlightFences_[curr]));
    hasRenderedFrame_ = true;
    queriesPending_[curr] = true;

    VkPresentInfoKHR presentInfo{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores = &renderFinishedSems_[imageIndex];
    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &swapchain_;
    presentInfo.pImageIndices = &imageIndex;

    VkResult presRes = vkQueuePresentKHR(ctx_.graphicsQueue, &presentInfo);
    if (presRes == VK_ERROR_OUT_OF_DATE_KHR || presRes == VK_SUBOPTIMAL_KHR || framebufferResized_) {
        recreateSwapchain();
    } else if (presRes != VK_SUCCESS) {
        throw std::runtime_error("vkQueuePresentKHR failed.");
    }
    return true;
}

void Renderer::collectTimestamps(uint32_t slot) {
    if (!queriesPending_[slot]) return;
    queriesPending_[slot] = false;

    std::array<uint64_t, kNumTimestamps> ts{};
    VkResult res = vkGetQueryPoolResults(
        ctx_.device, queryPool_, slot * kNumTimestamps, kNumTimestamps,
        sizeof(ts), ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (res != VK_SUCCESS) return;

    const double nsPerTick = static_cast<double>(ctx_.deviceProps.limits.timestampPeriod);
    for (uint32_t i = 0; i + 1 < kNumTimestamps; ++i) {
        passMsSum_[i] += static_cast<double>(ts[i + 1] - ts[i]) * nsPerTick * 1e-6;
    }
    worstFrameMs_ = std::max(
        worstFrameMs_, static_cast<double>(ts[kNumTimestamps - 1] - ts[0]) * nsPerTick * 1e-6);
    ++profiledFrames_;
}

void Renderer::printProfile() const {
    if (profiledFrames_ == 0) return;
    static const char* kNames[kNumTimestamps - 1] = {
        "TLAS build + clear", "Photon trace", "Caustic + haze resolve", "Path tracing",
        "Haze march", "Temporal", "Bloom + glare", "Tonemap + blit",
    };
    const double inv = 1.0 / static_cast<double>(profiledFrames_);
    double total = 0.0;
    std::cout << "GPU time per frame at " << renderExtent_.width << "x" << renderExtent_.height
              << " (avg over " << profiledFrames_ << " frames):\n";
    for (uint32_t i = 0; i + 1 < kNumTimestamps; ++i) {
        const double ms = passMsSum_[i] * inv;
        total += ms;
        std::printf("  %-22s %6.2f ms\n", kNames[i], ms);
    }
    std::printf("  %-22s %6.2f ms  (slowest frame %.2f ms)\n", "Total", total, worstFrameMs_);
}

void Renderer::saveScreenshotPPM(const std::string& filepath) {
    if (!hasRenderedFrame_) return;
    waitIdle();

    const uint32_t w = finalImg_.width;
    const uint32_t h = finalImg_.height;
    const VkDeviceSize byteSize = static_cast<VkDeviceSize>(w) * h * 4;

    Buffer readback = ctx_.createBuffer(
        byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);

    VkCommandBuffer cmd = ctx_.beginOneTimeCommands();
    if (finalImgLayout_ != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        ctx_.transitionImage(cmd, finalImg_.image,
                             finalImgLayout_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        finalImgLayout_ = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }

    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cmd, finalImg_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buffer, 1, &copy);
    ctx_.endOneTimeCommands(cmd);

    std::ofstream out(filepath, std::ios::binary);
    if (!out) {
        ctx_.destroyBuffer(readback);
        throw std::runtime_error("Failed to open screenshot file for writing: " + filepath);
    }
    out << "P6\n" << w << " " << h << "\n255\n";
    const auto* rgba = static_cast<const uint8_t*>(readback.mapped);
    std::vector<uint8_t> rgbRow(w * 3);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            rgbRow[x * 3 + 0] = rgba[(y * w + x) * 4 + 0];
            rgbRow[x * 3 + 1] = rgba[(y * w + x) * 4 + 1];
            rgbRow[x * 3 + 2] = rgba[(y * w + x) * 4 + 2];
        }
        out.write(reinterpret_cast<const char*>(rgbRow.data()), static_cast<std::streamsize>(rgbRow.size()));
    }
    out.close();
    ctx_.destroyBuffer(readback);
}

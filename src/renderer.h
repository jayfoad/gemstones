#pragma once

#include "scene.h"
#include "vk_context.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct AccelStruct {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    Buffer buffer{};
    VkDeviceAddress deviceAddress = 0;
};

class Renderer {
public:
    // renderScale <= 0 selects an automatic scale that keeps the ray-traced pixel count within budget
    Renderer(VkContext& ctx, GLFWwindow* window, const Scene& scene, float renderScale = 0.0f,
             bool vsync = true);
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    // Render one frame and present; returns false if window minimized
    bool renderFrame(const Scene& scene, uint32_t frameIndex);

    // Save the last rendered frame (finalImg) as a binary PPM image
    void saveScreenshotPPM(const std::string& filepath);

    void waitIdle() const;
    void notifyResize() { framebufferResized_ = true; }

    // Internal ray-traced resolution (may be lower than the window; upscaled on present)
    uint32_t width() const { return renderExtent_.width; }
    uint32_t height() const { return renderExtent_.height; }
    uint32_t windowWidth() const { return swapchainExtent_.width; }
    uint32_t windowHeight() const { return swapchainExtent_.height; }

    // Print average GPU time per pass (from timestamp queries)
    void printProfile() const;

private:
    static constexpr uint32_t kFramesInFlight = 2;
    // Keep in sync with CAUSTIC_RES / CAUSTIC_PHOTONS in shaders/common.glsl
    static constexpr uint32_t kCausticRes = 1536;
    static constexpr uint32_t kCausticPhotons = 786432; // spectral photons per frame
    // Keep in sync with BEAM_PHOTONS / HAZE_RES in shaders/common.glsl
    static constexpr uint32_t kBeamPhotons = 98304;
    static constexpr uint32_t kHazeResX = 224;
    static constexpr uint32_t kHazeResY = 112;
    static constexpr uint32_t kHazeResZ = 224;
    static constexpr uint32_t kNumTimestamps = 9;
    // Hit records in the shader binding table
    static constexpr uint32_t kSbtHitTriangles = 0; // gems, tabletop: hardware triangle intersection
    static constexpr uint32_t kSbtHitAnalytic = 1;  // curved solids: intersection shader
    // Instance masks, so that a ray known to be inside a gem can leave the solids out.
    // Keep in sync with MASK_TRIANGLES / MASK_SOLIDS in shaders/common.glsl.
    static constexpr uint32_t kMaskTriangles = 0x01;
    static constexpr uint32_t kMaskSolids = 0x02;
    static constexpr uint64_t kAutoPixelBudget = 1600ull * 900ull;

    void createSwapchain();
    void destroySwapchain();
    void recreateSwapchain();

    void createStaticGeometryAndBLAS(const Scene& scene);
    void createTLASResources(size_t instanceCount);
    void createPersistentResources();
    void createRenderTargets();
    void destroyRenderTargets();

    void createPipelines();
    void createDescriptorPoolAndSets();
    void updateRenderTargetDescriptors();

    void recordTLASBuild(VkCommandBuffer cmd, uint32_t slot, const Scene& scene);

    VkContext& ctx_;
    GLFWwindow* window_ = nullptr;
    bool framebufferResized_ = false;
    bool hasRenderedFrame_ = false;

    // Swapchain
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchainFormat_ = VK_FORMAT_UNDEFINED;
    VkExtent2D swapchainExtent_{0, 0};
    VkExtent2D renderExtent_{0, 0};
    float requestedRenderScale_ = 0.0f;
    bool vsync_ = true;

    // GPU timestamp profiling
    VkQueryPool queryPool_ = VK_NULL_HANDLE;
    std::array<bool, kFramesInFlight> queriesPending_{};
    std::array<double, kNumTimestamps - 1> passMsSum_{};
    double worstFrameMs_ = 0.0;
    uint64_t profiledFrames_ = 0;
    void collectTimestamps(uint32_t slot);
    std::vector<VkImage> swapchainImages_;
    std::vector<VkImageView> swapchainViews_;

    // Sync & Command Buffers
    std::array<VkCommandBuffer, kFramesInFlight> cmdBuffers_{};
    std::array<VkSemaphore, kFramesInFlight> imageAvailableSems_{};
    std::vector<VkSemaphore> renderFinishedSems_; // 1 per swapchain image
    std::array<VkFence, kFramesInFlight> inFlightFences_{};

    // Scene Static GPU Buffers & BLAS
    Buffer vertexBuffer_{};
    Buffer indexBuffer_{};
    Buffer meshInfoBuffer_{};
    Buffer materialBuffer_{};
    Buffer analyticPrimBuffer_{}; // the curved solids' primitives, read by the intersection code
    Buffer aabbBuffer_{};         // and their boxes, which their BLASes are built from
    std::vector<AccelStruct> blasList_;

    // Dynamic per-frame TLAS & UBO
    std::array<AccelStruct, kFramesInFlight> tlas_{};
    std::array<Buffer, kFramesInFlight> tlasScratch_{};
    std::array<Buffer, kFramesInFlight> instanceBuffers_{};
    std::array<Buffer, kFramesInFlight> sceneUboBuffers_{};
    size_t maxInstances_ = 0;

    // Caustic Photon Accumulation Buffer & Ping-Pong Caustic Textures
    Buffer causticAccumBuffer_{};
    std::array<Image, kFramesInFlight> causticImgs_{};
    std::array<VkImageLayout, kFramesInFlight> causticLayouts_{
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED};

    // Haze: photon accumulation buffer and the 3D fluence volume it is resolved into
    Buffer hazeAccumBuffer_{};
    Image hazeVolumeImg_{};

    // Full-res & Half-res Render Targets
    Image rawHdrImg_{};
    Image gbufMetaImg_{};
    Image hazeImg_{};      // half-res haze radiance (rgb) and surface distance (a)
    Image compositeImg_{}; // accumulated picture plus haze: what bloom and tone mapping read
    std::array<Image, kFramesInFlight> historyImgs_{};
    std::array<VkImageLayout, kFramesInFlight> historyLayouts_{
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_UNDEFINED};
    Image bloomAImg_{};
    Image bloomBImg_{};
    Image glareImg_{};
    Image finalImg_{};
    VkImageLayout finalImgLayout_ = VK_IMAGE_LAYOUT_UNDEFINED;

    VkSampler linearSampler_ = VK_NULL_HANDLE;

    // Pipelines & Layouts
    VkDescriptorSetLayout causticTraceDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout causticTracePL_ = VK_NULL_HANDLE;
    VkPipeline causticTracePipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout causticResolveDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout causticResolvePL_ = VK_NULL_HANDLE;
    VkPipeline causticResolvePipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout hazeResolveDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout hazeResolvePL_ = VK_NULL_HANDLE;
    VkPipeline hazeResolvePipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout hazeMarchDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout hazeMarchPL_ = VK_NULL_HANDLE;
    VkPipeline hazeMarchPipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout rtDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout rtPL_ = VK_NULL_HANDLE;
    VkPipeline rtPipe_ = VK_NULL_HANDLE;
    Buffer sbtBuffer_{};
    VkStridedDeviceAddressRegionKHR sbtRaygen_{};
    VkStridedDeviceAddressRegionKHR sbtMiss_{};
    VkStridedDeviceAddressRegionKHR sbtHit_{};
    VkStridedDeviceAddressRegionKHR sbtCallable_{};

    VkDescriptorSetLayout temporalDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout temporalPL_ = VK_NULL_HANDLE;
    VkPipeline temporalPipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout bloomDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout bloomPL_ = VK_NULL_HANDLE;
    VkPipeline bloomPipe_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout tonemapDSL_ = VK_NULL_HANDLE;
    VkPipelineLayout tonemapPL_ = VK_NULL_HANDLE;
    VkPipeline tonemapPipe_ = VK_NULL_HANDLE;

    // Descriptor Pool & Pre-allocated Sets
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kFramesInFlight> causticTraceDS_{};
    std::array<VkDescriptorSet, kFramesInFlight> causticResolveDS_{};
    std::array<VkDescriptorSet, kFramesInFlight> hazeResolveDS_{};
    std::array<VkDescriptorSet, kFramesInFlight> hazeMarchDS_{};
    std::array<VkDescriptorSet, kFramesInFlight> rtDS_{};
    std::array<VkDescriptorSet, kFramesInFlight> temporalDS_{};
    std::array<VkDescriptorSet, kFramesInFlight> bloomExtractDS_{};
    VkDescriptorSet bloomBlurHDS_ = VK_NULL_HANDLE;
    VkDescriptorSet bloomBlurVDS_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kFramesInFlight> bloomGlareDS_{};
    std::array<VkDescriptorSet, kFramesInFlight> tonemapDS_{};
};

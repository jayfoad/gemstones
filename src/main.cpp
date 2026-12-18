#include "renderer.h"
#include "scene.h"
#include "vk_context.h"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace {

struct AppConfig {
    uint32_t width = 1600;
    uint32_t height = 900;
    bool validation = false;
    bool fullscreen = false;
    bool profile = false;
    bool verbose = false;
    bool vsync = true;
    bool freeze = false;
    float renderScale = 0.0f; // 0 = automatic
    uint32_t maxFrames = 0; // 0 = run indefinitely
    float timeOffset = 0.0f;
    std::string screenshotPath;
};

AppConfig parseArgs(int argc, char** argv) {
    AppConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--width" && i + 1 < argc) {
            cfg.width = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (arg == "--height" && i + 1 < argc) {
            cfg.height = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (arg == "--validation") {
            cfg.validation = true;
        } else if (arg == "--fullscreen") {
            cfg.fullscreen = true;
        } else if (arg == "--no-vsync") {
            cfg.vsync = false;
        } else if (arg == "--freeze") {
            cfg.freeze = true;
        } else if (arg == "--profile") {
            cfg.profile = true;
        } else if (arg == "--verbose" || arg == "-v") {
            cfg.verbose = true;
        } else if (arg == "--render-scale" && i + 1 < argc) {
            cfg.renderScale = std::strtof(argv[++i], nullptr);
        } else if (arg == "--frames" && i + 1 < argc) {
            cfg.maxFrames = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (arg == "--time-offset" && i + 1 < argc) {
            cfg.timeOffset = std::strtof(argv[++i], nullptr);
        } else if (arg == "--screenshot" && i + 1 < argc) {
            cfg.screenshotPath = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "gemstones — standalone Vulkan ray tracing demo\n"
                      << "Usage: gemstones [options]\n"
                      << "  --width W          Window width (default 1600)\n"
                      << "  --height H         Window height (default 900)\n"
                      << "  --fullscreen       Borderless fullscreen on the primary monitor\n"
                      << "  --render-scale S   Internal resolution scale 0.1..1 (default: automatic)\n"
                      << "  --no-vsync         Render as fast as possible instead of at the display rate\n"
                      << "  --profile          Print average GPU time per pass on exit\n"
                      << "  --validation       Enable Vulkan validation layers\n"
                      << "  --frames N         Exit after rendering N frames\n"
                      << "  --time-offset T    Start autonomous scene at T seconds\n"
                      << "  --freeze           Hold the scene still at the start time (for inspecting noise)\n"
                      << "  --screenshot PATH  Save final frame as PPM image\n"
                      << "  -v, --verbose      Print the GPU, scene and frame statistics\n";
            std::exit(0);
        }
    }
    return cfg;
}

void framebufferResizeCallback(GLFWwindow* window, int /*width*/, int /*height*/) {
    auto* renderer = static_cast<Renderer*>(glfwGetWindowUserPointer(window));
    if (renderer) renderer->notifyResize();
}

void keyCallback(GLFWwindow* window, int key, int /*scancode*/, int action, int /*mods*/) {
    if (action == GLFW_PRESS && (key == GLFW_KEY_ESCAPE || key == GLFW_KEY_Q)) {
        glfwSetWindowShouldClose(window, GLFW_TRUE);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        AppConfig cfg = parseArgs(argc, argv);

        if (!glfwInit()) {
            throw std::runtime_error("Failed to initialize GLFW.");
        }
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

        GLFWmonitor* monitor = nullptr;
        if (cfg.fullscreen) {
            monitor = glfwGetPrimaryMonitor();
            if (const GLFWvidmode* mode = monitor ? glfwGetVideoMode(monitor) : nullptr) {
                cfg.width = static_cast<uint32_t>(mode->width);
                cfg.height = static_cast<uint32_t>(mode->height);
                glfwWindowHint(GLFW_REFRESH_RATE, mode->refreshRate);
            } else {
                monitor = nullptr;
            }
        }

        GLFWwindow* window = glfwCreateWindow(
            static_cast<int>(cfg.width), static_cast<int>(cfg.height),
            "gemstones", monitor, nullptr);
        if (!window) {
            glfwTerminate();
            throw std::runtime_error("Failed to create GLFW window.");
        }

        glfwSetKeyCallback(window, keyCallback);

        {
            VkContext ctx;
            ctx.init(window, cfg.validation);

            Scene scene;
            Renderer renderer(ctx, window, scene, cfg.renderScale, cfg.vsync);

            if (cfg.verbose) {
                const uint32_t api = ctx.deviceProps.apiVersion;
                // Faceted and flat surfaces are triangles; curved ones are exact, and the
                // acceleration structure holds only boxes around pieces of them
                size_t triangles = 0, boxes = 0;
                for (const auto& mesh : scene.meshes()) {
                    triangles += mesh.indices.size() / 3;
                    boxes += mesh.prims.size();
                }
                std::cout << "GPU: " << ctx.deviceProps.deviceName << " (Vulkan "
                          << VK_VERSION_MAJOR(api) << "." << VK_VERSION_MINOR(api) << "."
                          << VK_VERSION_PATCH(api) << ")\n"
                          << "Scene: " << triangles << " triangles, " << boxes
                          << " boxes around analytic surfaces\n"
                          << "Rendering at " << renderer.width() << "x" << renderer.height()
                          << " in a " << renderer.windowWidth() << "x" << renderer.windowHeight()
                          << " window\n";
            }

            glfwSetWindowUserPointer(window, &renderer);
            glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);

            using Clock = std::chrono::steady_clock;
            const auto startTime = Clock::now();
            auto lastFpsTime = startTime;
            uint32_t fpsFrames = 0;
            uint32_t frameIndex = 0;

            while (!glfwWindowShouldClose(window)) {
                glfwPollEvents();

                const auto now = Clock::now();
                float elapsed = std::chrono::duration<float>(now - startTime).count();
                // When running fixed-frame screenshot/benchmark mode, use smooth 60fps steps for deterministic convergence
                float sceneTime = cfg.timeOffset;
                if (!cfg.freeze) {
                    sceneTime += (cfg.maxFrames > 0) ? (static_cast<float>(frameIndex) / 60.0f) : elapsed;
                }

                scene.update(sceneTime, frameIndex, renderer.width(), renderer.height());

                if (renderer.renderFrame(scene, frameIndex)) {
                    ++frameIndex;
                    ++fpsFrames;
                } else {
                    glfwWaitEventsTimeout(0.05); // minimised or mid-resize: don't spin
                }

                float dtFps = std::chrono::duration<float>(now - lastFpsTime).count();
                if (dtFps >= 0.5f) {
                    float fps = static_cast<float>(fpsFrames) / dtFps;
                    float ms = 1000.0f / std::max(fps, 0.001f);
                    std::ostringstream title;
                    title << "gemstones | "
                          << renderer.width() << "x" << renderer.height() << " | "
                          << std::fixed << std::setprecision(1) << fps << " FPS ("
                          << std::setprecision(2) << ms << " ms)";
                    glfwSetWindowTitle(window, title.str().c_str());
                    fpsFrames = 0;
                    lastFpsTime = now;
                }

                if (cfg.maxFrames > 0 && frameIndex >= cfg.maxFrames) {
                    break;
                }
            }

            renderer.waitIdle();

            const float totalSec =
                std::chrono::duration<float>(Clock::now() - startTime).count();
            if (cfg.verbose && frameIndex > 0 && totalSec > 0.0f) {
                std::cout << "Rendered " << frameIndex << " frames in "
                          << std::fixed << std::setprecision(2) << totalSec << " s ("
                          << std::setprecision(1) << (static_cast<float>(frameIndex) / totalSec)
                          << " avg FPS).\n";
            }

            if (cfg.profile || cfg.verbose) {
                renderer.printProfile();
            }

            if (!cfg.screenshotPath.empty()) {
                renderer.saveScreenshotPPM(cfg.screenshotPath);
                if (cfg.verbose) {
                    std::cout << "Saved screenshot: " << cfg.screenshotPath << "\n";
                }
            }

            glfwSetWindowUserPointer(window, nullptr);
        }

        glfwDestroyWindow(window);
        glfwTerminate();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << "\n";
        glfwTerminate();
        return 1;
    }
}

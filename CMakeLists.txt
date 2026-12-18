cmake_minimum_required(VERSION 3.20)
project(gemstones LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Vulkan REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GLFW REQUIRED IMPORTED_TARGET glfw3)
pkg_check_modules(GLM REQUIRED IMPORTED_TARGET glm)

find_program(GLSLC_EXECUTABLE glslc REQUIRED)

set(SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_OUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")

set(SHADERS
    caustic_trace.comp
    caustic_resolve.comp
    haze_resolve.comp
    haze_march.comp
    raygen.rgen
    closesthit.rchit
    closesthit_analytic.rchit
    intersection.rint
    miss.rmiss
    temporal.comp
    bloom.comp
    tonemap.comp
)

set(SPIRV_OUTPUTS "")
foreach(SHADER ${SHADERS})
    set(SRC "${SHADER_DIR}/${SHADER}")
    set(DST "${SHADER_OUT_DIR}/${SHADER}.spv")
    add_custom_command(
        OUTPUT "${DST}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O -I "${SHADER_DIR}" "${SRC}" -o "${DST}"
        DEPENDS "${SRC}" "${SHADER_DIR}/common.glsl" "${SHADER_DIR}/analytic.glsl"
        COMMENT "Compiling shader ${SHADER}"
        VERBATIM
    )
    list(APPEND SPIRV_OUTPUTS "${DST}")
endforeach()

add_custom_target(compile_shaders ALL DEPENDS ${SPIRV_OUTPUTS})

add_executable(gemstones
    src/main.cpp
    src/vk_context.cpp
    src/geometry.cpp
    src/scene.cpp
    src/renderer.cpp
)

add_dependencies(gemstones compile_shaders)

target_compile_definitions(gemstones PRIVATE
    SHADER_DIR="${SHADER_OUT_DIR}"
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
)

target_compile_options(gemstones PRIVATE
    -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
)

target_link_libraries(gemstones PRIVATE
    Vulkan::Vulkan
    PkgConfig::GLFW
    PkgConfig::GLM
)

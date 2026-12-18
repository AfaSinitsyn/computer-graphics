#pragma once

#include "lab_math.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace lab {

struct Vertex {
    float position[3];
    float uv[2];
    float normal[3];
};
static_assert(sizeof(Vertex)==32 && std::is_standard_layout_v<Vertex>);

struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint16_t> indices;
};

inline Mesh makeParallelepiped(Vec3 dimensions) {
    if (!(dimensions.x>0 && dimensions.y>0 && dimensions.z>0))
        throw std::runtime_error("Parallelepiped dimensions must be positive");
    constexpr int signs[8][3] = {
        {-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},
        {-1,-1,1},{1,-1,1},{1,1,1},{-1,1,1}
    };
    // Four vertices per face: the same corner has different normals on its faces.
    constexpr int faces[6][4]={
        {0,3,2,1}, {4,5,6,7}, {0,4,7,3},
        {1,2,6,5}, {0,1,5,4}, {3,7,6,2}
    };
    std::array<Vec3,8> corners{};
    for (size_t i=0; i<corners.size(); ++i)
        corners[i]={0.5f*dimensions.x*signs[i][0],
                    0.5f*dimensions.y*signs[i][1],
                    0.5f*dimensions.z*signs[i][2]};
    // PNG rows start at the top: v=0 is the top edge of the image.
    constexpr float face_uv[6][4][2]={
        {{0,1},{0,0},{1,0},{1,1}},
        {{1,1},{0,1},{0,0},{1,0}},
        {{1,1},{0,1},{0,0},{1,0}},
        {{0,1},{0,0},{1,0},{1,1}},
        {{0,1},{1,1},{1,0},{0,0}},
        {{0,1},{0,0},{1,0},{1,1}}
    };
    Mesh result{};
    result.vertices.resize(24);
    result.indices.resize(36);
    for (size_t face=0; face<6; ++face) {
        const Vec3 a=corners[faces[face][0]];
        const Vec3 b=corners[faces[face][1]];
        const Vec3 c=corners[faces[face][2]];
        const Vec3 n=normalize(cross(b-a,c-a));
        for (size_t j=0; j<4; ++j) {
            const Vec3 p=corners[faces[face][j]];
            auto& vertex=result.vertices[face*4+j];
            const float position[3]={p.x,p.y,p.z};
            const float normal[3]={n.x,n.y,n.z};
            for (int axis=0; axis<3; ++axis) {
                vertex.position[axis]=position[axis];
                vertex.normal[axis]=normal[axis];
            }
            vertex.uv[0]=face_uv[face][j][0];
            vertex.uv[1]=face_uv[face][j][1];
        }
        const uint16_t base=static_cast<uint16_t>(face*4);
        const uint16_t local_indices[6]={0,1,2,0,2,3};
        for (size_t j=0; j<6; ++j)
            result.indices[face*6+j]=base+local_indices[j];
    }
    return result;
}

// A closed square pyramid. Each triangle has its own vertices and flat normal.
inline Mesh makePyramid() {
    constexpr Vec3 points[]={
        {-0.5f,-0.5f,-0.5f},{0.5f,-0.5f,-0.5f},
        {0.5f,-0.5f,0.5f},{-0.5f,-0.5f,0.5f},{0,0.5f,0}
    };
    constexpr int triangles[6][3]={
        {0,4,1},{1,4,2},{2,4,3},{3,4,0},{0,1,2},{0,2,3}
    };
    constexpr float uv[3][2]={{0,1},{0.5f,0},{1,1}};
    Mesh result;
    for (const auto& triangle:triangles) {
        const Vec3 normal=normalize(cross(points[triangle[1]]-points[triangle[0]],
                                          points[triangle[2]]-points[triangle[0]]));
        for (int i=0; i<3; ++i) {
            const Vec3 p=points[triangle[i]];
            result.indices.push_back(static_cast<uint16_t>(result.vertices.size()));
            result.vertices.push_back({{p.x,p.y,p.z},{uv[i][0],uv[i][1]},
                                       {normal.x,normal.y,normal.z}});
        }
    }
    return result;
}

struct ObjectState {
    float position[3]{};
    float rotation[3]{}; // degrees
    float scale[3]{1.0f,1.0f,1.0f};
    float color[3]{1.0f,1.0f,1.0f};
    float specular[3]{0.7f,0.7f,0.7f};
    float shininess=32.0f;
};

inline Mat4 modelMatrix(const ObjectState& object) {
    const Vec3 position{object.position[0],object.position[1],object.position[2]};
    const Vec3 angles{object.rotation[0],object.rotation[1],object.rotation[2]};
    return translation(position)*rotationZ(radians(angles.z))*
           rotationY(radians(angles.y))*rotationX(radians(angles.x))*
           scaling({object.scale[0],object.scale[1],object.scale[2]});
}

struct Camera {
    float position[3]{0,6.2f,-12};
    float rotation[3]{21.5f,0,0}; // degrees; looks along local +Z
    float fov=50.0f;
    float ortho_height=10.0f;
};

inline Mat4 viewMatrix(const Camera& camera) {
    // Inverse of T * Rz * Ry * Rx: reverse the order and negate each parameter.
    return rotationX(radians(-camera.rotation[0]))*
           rotationY(radians(-camera.rotation[1]))*
           rotationZ(radians(-camera.rotation[2]))*
           translation({-camera.position[0],-camera.position[1],-camera.position[2]});
}

struct DirectionalLight {
    float direction[3]{-0.5f,-1.0f,1.0f}; // direction in which rays travel
    float color[3]{1.0f,1.0f,1.0f};
    float intensity=0.9f;
};
struct PointLight {
    float position[3]{-2,2,-3};
    float color[3]{1.0f,0.65f,0.35f};
    float intensity=8.0f;
};
struct SpotLight {
    float position[3]{2,2,-3};
    float direction[3]{-2,-2,3};
    float color[3]{0.4f,0.65f,1.0f};
    float intensity=16.0f;
    float inner_angle=15.0f; // cone half-angles, degrees
    float outer_angle=25.0f;
};

// vec4 fields keep C++ and GLSL alignment simple (std140 / std430).
struct alignas(16) SceneUniforms {
    Mat4 view_projection;
    Mat4 shadow_projection;
    float camera_position[4];
    float ambient[4]; // rgb and intensity
    float light_direction[4];
    float light_color[4]; // rgb and intensity
    uint32_t light_counts[4]; // point count, spot count, padding
    float shadow_parameters[4]; // enabled, padding
};
struct alignas(16) ShadowUniforms {
    Mat4 view_projection;
};
struct alignas(16) ModelUniforms {
    Mat4 model;
    float specular[4];
    float parameters[4]; // shininess, unlit sky, UV scale, padding
    float base_color[4];
};
struct alignas(16) PointLightGPU {
    float position[4];
    float color[4]; // rgb and intensity
};
struct alignas(16) SpotLightGPU {
    float position[4];
    float direction[4];
    float color[4];
    float cutoffs[4]; // cos(inner), cos(outer), padding
};
static_assert(sizeof(SceneUniforms)==224 && offsetof(SceneUniforms,light_counts)==192);
static_assert(sizeof(ShadowUniforms)==64 && offsetof(SceneUniforms,shadow_parameters)==208);
static_assert(sizeof(ModelUniforms)==112 && offsetof(ModelUniforms,base_color)==96);
static_assert(sizeof(PointLightGPU)==32 && sizeof(SpotLightGPU)==64);

} // namespace lab

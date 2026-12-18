#version 450

layout(location=0) in vec3 inPosition;
layout(location=1) in vec2 inUV;
layout(location=2) in vec3 inNormal;

layout(set=0,binding=0,std140) uniform SceneUniforms {
    mat4 viewProjection;
    mat4 shadowProjection;
    vec4 cameraPosition;
    vec4 ambient;
    vec4 lightDirection;
    vec4 lightColor;
    uvec4 lightCounts;
    vec4 shadowParameters;
} scene;
layout(set=1,binding=0,std140) uniform ModelUniforms {
    mat4 matrix;
    vec4 specular;
    vec4 parameters;
    vec4 baseColor;
} model;

layout(location=0) out vec3 worldPosition;
layout(location=1) out vec3 worldNormal;
layout(location=2) out vec2 uv;
layout(location=3) out vec4 shadowPosition;

void main() {
    vec4 position=model.matrix*vec4(inPosition,1.0);
    worldPosition=position.xyz;
    // The inverse transpose also works with non-uniform object scaling.
    worldNormal=transpose(inverse(mat3(model.matrix)))*inNormal;
    uv=inUV*model.parameters.z;
    shadowPosition=scene.shadowProjection*position;
    gl_Position=scene.viewProjection*position;
}

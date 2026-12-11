#version 450

layout(location=0) in vec3 inPosition;
layout(set=0,binding=0,std140) uniform ShadowUniforms {
    mat4 viewProjection;
} shadow;
layout(set=1,binding=0,std140) uniform ModelUniforms {
    mat4 matrix;
} model;

void main() {
    gl_Position=shadow.viewProjection*model.matrix*vec4(inPosition,1.0);
}

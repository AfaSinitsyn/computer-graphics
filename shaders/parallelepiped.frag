#version 450

layout(location=0) in vec3 worldPosition;
layout(location=1) in vec3 worldNormal;
layout(location=2) in vec2 uv;
layout(location=3) in vec4 shadowPosition;
layout(location=0) out vec4 outColor;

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
layout(set=0,binding=3) uniform sampler2DShadow shadowTexture;
layout(set=1,binding=0,std140) uniform ModelUniforms {
    mat4 matrix;
    vec4 specular;
    vec4 parameters;
    vec4 baseColor;
} model;

layout(set=1,binding=1) uniform sampler2D albedoTexture;
layout(push_constant) uniform DrawParameters {
    uint effect; // 0: ordinary; 1..6: animated texture modes
    float time;
} draw;

struct PointLight {
    vec4 position;
    vec4 color; // rgb and intensity
};
struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    vec4 cutoffs; // cos(inner), cos(outer)
};
// Unsized arrays in storage buffers: no fixed light count in the shader.
layout(set=0,binding=1,std430) readonly buffer PointLights {
    PointLight lights[];
} points;
layout(set=0,binding=2,std430) readonly buffer SpotLights {
    SpotLight lights[];
} spots;

vec3 safeNormalize(vec3 v) {
    return v*inversesqrt(max(dot(v,v),0.000001));
}

// All directions and positions used below are in world space.
vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo) {
    float diffuse=max(dot(N,L),0.0);
    vec3 H=safeNormalize(L+V);
    float specular=diffuse>0.0
        ? pow(max(dot(N,H),0.0),model.parameters.x) : 0.0;
    return radiance*(albedo*diffuse+model.specular.rgb*specular);
}

float noise(float seed) {
    return fract(sin(seed*127.1)*43758.5453);
}

mat2 rotateUV(float angle) {
    float c=cos(angle),s=sin(angle);
    return mat2(c,s,-s,c);
}

vec3 samplePair(vec2 firstUV,vec2 secondUV,float time) {
    vec3 first=texture(albedoTexture,firstUV).rgb;
    vec3 second=texture(albedoTexture,secondUV).rgb;
    float weight=0.15+0.12*sin(time*1.3);
    return mix(first,second,weight);
}

vec3 discoTint(float time) {
    return vec3(0.70)+0.30*cos(vec3(0.0,2.1,4.2)+time);
}

vec3 sampleAlbedo() {
    if (draw.effect==0u)
        return texture(albedoTexture,uv).rgb;

    float t=draw.time;
    vec2 center=uv-0.5;
    float beat=floor(t*10.0);
    vec2 shake=(vec2(noise(beat),noise(beat+19.0))-0.5)*0.09;
    vec3 color;

    if (draw.effect==1u) {
        // Jittering image with red/blue channels displaced in opposite directions.
        vec2 p=uv+shake+vec2(0.018*sin(uv.y*42.0+t*9.0),0.0);
        vec2 split=vec2(0.018+0.010*sin(t*3.0),0.0);
        color=vec3(texture(albedoTexture,p+split).r,
                   texture(albedoTexture,p).g,
                   texture(albedoTexture,p-split).b);
        color*=discoTint(t*0.7);
    } else if (draw.effect==2u) {
        // Deliberately coarse pixels and color levels; this does not edit the PNG.
        float grid=12.0+floor(6.0*(0.5+0.5*sin(t*1.8)));
        vec2 p=(floor((uv+shake)*grid)+0.5)/grid;
        color=samplePair(p,p+vec2(1.0/grid,0.0),t);
        color=floor(clamp(color,0.0,1.0)*7.0+0.5)/7.0;
        float gray=dot(color,vec3(0.2126,0.7152,0.0722));
        color=mix(vec3(gray),color,1.8)*discoTint(t);
    } else if (draw.effect==3u) {
        // The center and the border rotate through different angles.
        float angle=t*0.7+length(center)*7.0*sin(t*0.8);
        vec2 p=rotateUV(angle)*center+0.5;
        vec2 q=rotateUV(-angle*0.5)*(center*1.7)+0.5;
        color=samplePair(p,q,t)*discoTint(t*0.5);
    } else if (draw.effect==4u) {
        // Fold the polar angle into six mirrored sectors.
        float angle=atan(center.y,center.x)+t*0.35;
        float sector=6.2831853/6.0;
        angle=abs(mod(angle,sector)-sector*0.5);
        vec2 p=length(center)*vec2(cos(angle),sin(angle))*1.6+0.5;
        vec2 drift=vec2(0.12*sin(t*0.5),0.10*cos(t*0.4));
        color=samplePair(p+drift,p.yx-drift,t)*discoTint(t*0.6);
    } else if (draw.effect==5u) {
        // Moving copies and continuously changing colored stripes.
        vec2 p=center*(1.0+0.18*sin(t))+0.5+vec2(t*0.06,0.0);
        vec2 q=uv*2.0-vec2(t*0.04,t*0.03);
        float stripe=0.5+0.5*sin(uv.y*17.0-t*2.0);
        color=samplePair(p,q,t)*discoTint(t+stripe*2.5);
    } else {
        // Combine the coarse image, twisting UVs, jitter and channel separation.
        vec2 p=rotateUV(0.8*sin(t)+length(center)*4.0*sin(t*0.6))*center;
        p=p*(1.0+0.18*sin(t*2.0))+0.5+shake;
        float grid=18.0+floor(12.0*(0.5+0.5*sin(t*1.1)));
        p=(floor(p*grid)+0.5)/grid;
        vec2 split=vec2(0.035*sin(t*2.7),0.012*cos(t*2.1));
        vec3 first=vec3(texture(albedoTexture,p+split).r,
                        texture(albedoTexture,p).g,
                        texture(albedoTexture,p-split).b);
        vec3 second=texture(albedoTexture,uv*2.0-shake*2.0+vec2(t*0.03,0.0)).rgb;
        color=mix(first,second,0.15+0.12*sin(t*1.3));
        color=floor(clamp(color,0.0,1.0)*11.0+0.5)/11.0;
        color*=discoTint(t*0.9);
    }
    return clamp(color,0.0,1.0);
}

float sunlightVisibility() {
    if (scene.shadowParameters.x<0.5) return 1.0;
    vec3 p=shadowPosition.xyz/shadowPosition.w;
    vec2 shadowUV=p.xy*0.5+0.5;
    if (p.z<=0.0 || p.z>=1.0 ||
        any(lessThan(shadowUV,vec2(0.0))) || any(greaterThan(shadowUV,vec2(1.0))))
        return 1.0;
    return texture(shadowTexture,vec3(shadowUV,p.z));
}

void main() {
    vec3 albedo=sampleAlbedo()*model.baseColor.rgb;
    if (model.parameters.y>0.5) {
        outColor=vec4(albedo,1.0); // Sky texture is not affected by scene lighting.
        return;
    }
    vec3 N=safeNormalize(worldNormal);
    vec3 V=safeNormalize(scene.cameraPosition.xyz-worldPosition);

    // Ambient is added once for the whole scene.
    vec3 color=albedo*scene.ambient.rgb*scene.ambient.w;
    vec3 L=-safeNormalize(scene.lightDirection.xyz);
    vec3 sunlight=scene.lightColor.rgb*scene.lightColor.w*sunlightVisibility();
    color+=blinnPhong(N,V,L,sunlight,albedo);

    for (uint i=0; i<scene.lightCounts.x; ++i) {
        vec3 toLight=points.lights[i].position.xyz-worldPosition;
        float distanceSquared=max(dot(toLight,toLight),0.0001);
        vec3 radiance=points.lights[i].color.rgb*points.lights[i].color.w/distanceSquared;
        color+=blinnPhong(N,V,safeNormalize(toLight),radiance,albedo);
    }
    for (uint i=0; i<scene.lightCounts.y; ++i) {
        vec3 toLight=spots.lights[i].position.xyz-worldPosition;
        L=safeNormalize(toLight);
        float distanceSquared=max(dot(toLight,toLight),0.0001);
        float theta=dot(-L,safeNormalize(spots.lights[i].direction.xyz));
        float inner=spots.lights[i].cutoffs.x;
        float outer=spots.lights[i].cutoffs.y;
        // Equal angles give a hard edge; different angles give a smooth transition.
        float cone=inner-outer>0.000001
            ? clamp((theta-outer)/(inner-outer),0.0,1.0)
            : step(outer,theta);
        vec3 radiance=spots.lights[i].color.rgb*spots.lights[i].color.w*cone/distanceSquared;
        color+=blinnPhong(N,V,L,radiance,albedo);
    }
    outColor=vec4(color,1.0);
}

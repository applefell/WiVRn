/*
 * WiVRn VR streaming
 * Copyright (C) 2022  Guillaume Meunier <guillaume.meunier@centraliens.net>
 * Copyright (C) 2022  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
#version 450

layout(push_constant) uniform pc
{
	ivec4 rgb_rect;
	ivec4 a_rect;
	vec4 scale;
	vec4 bias;
	vec4 post_process; // x: sharpening, y: vibrance, z: gamma, w: contrast
	float brightness;
};

#ifdef VERT_SHADER

layout (location = 0) in vec2 vPosition;
layout (location = 1) in uvec2 vUV;

layout(location = 0) out vec4 outUV;

void main()
{
	gl_Position = vec4(vPosition, 0.0, 1.0);
	vec2 uv = vUV;
	outUV.xy = (uv + rgb_rect.xy) / rgb_rect.zw;
	outUV.zw = (uv + a_rect.xy) / a_rect.zw;
}
#endif

#ifdef FRAG_SHADER

layout(constant_id = 0) const int alpha = 1;
layout(constant_id = 1) const bool do_srgb = false;

layout(set = 0, binding = 0) uniform sampler2D rgb[alpha + 1];

layout(location = 0) in vec4 inUV;

layout(location = 0) out vec4 outColor;

float sRGB_to_linear(float x)
{
	if (x <= 0.04045)
		return x / 12.92;
	return pow((x + 0.055) / 1.055, 2.4);
}

vec4 sRGB_to_linear_rgba(vec4 x)
{
	return vec4(
	        sRGB_to_linear(x.r),
	        sRGB_to_linear(x.g),
	        sRGB_to_linear(x.b),
	        x.a);
}

float linear_to_sRGB(float x)
{
	if (x <= 0.0031308)
		return 12.92 * x;
	return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

vec3 linear_to_sRGB_rgb(vec3 x)
{
	return vec3(
	        linear_to_sRGB(x.r),
	        linear_to_sRGB(x.g),
	        linear_to_sRGB(x.b));
}

// 5-tap FidelityFX CAS-inspired contrast-adaptive sharpening in source texel space
vec3 cas_sharpen(vec3 center, vec2 uv, vec2 texel, float sharpness)
{
	vec3 n = texture(rgb[0], uv + vec2(0.0, -texel.y)).rgb;
	vec3 s = texture(rgb[0], uv + vec2(0.0, texel.y)).rgb;
	vec3 e = texture(rgb[0], uv + vec2(texel.x, 0.0)).rgb;
	vec3 w = texture(rgb[0], uv + vec2(-texel.x, 0.0)).rgb;

	vec3 min_rgb = min(center, min(min(n, s), min(e, w)));
	vec3 max_rgb = max(center, max(max(n, s), max(e, w)));

	// Soft local contrast weight: limits sharpening on flat gradients & clipped edges
	vec3 amp = clamp(min(min_rgb, 1.0 - max_rgb) / max(max_rgb, vec3(1e-4)), 0.0, 1.0);
	amp = sqrt(amp);

	// Peak negative lobe weight (-0.2 at sharpness = 1.0, scaled down to avoid ringing)
	float peak = -1.0 / mix(8.0, 5.0, sharpness);
	vec3 weight = amp * peak * sharpness;
	vec3 rcp_weight = 1.0 / (1.0 + 4.0 * weight);

	vec3 result = (center + (n + s + e + w) * weight) * rcp_weight;
	return clamp(result, 0.0, 1.0);
}

vec3 apply_color_adjust(vec3 color, float vibrance, float gamma, float contrast, float bright)
{
	if (vibrance != 0.0)
	{
		float luma = dot(color, vec3(0.2126, 0.7152, 0.0722));
		float max_c = max(color.r, max(color.g, color.b));
		float min_c = min(color.r, min(color.g, color.b));
		float sat = max_c - min_c;
		float amt = vibrance >= 0.0 ? vibrance * (1.0 - sat) : vibrance;
		color = mix(vec3(luma), color, 1.0 + amt);
	}

	if (contrast != 1.0 || bright != 0.0)
	{
		color = (color - 0.5) * contrast + 0.5 + bright;
	}

	color = clamp(color, 0.0, 1.0);

	if (gamma != 1.0)
	{
		color = mix(vec3(0.0), pow(max(color, vec3(1e-6)), vec3(1.0 / gamma)), greaterThan(color, vec3(0.0)));
	}

	return color;
}

void main()
{
	if (alpha == 1)
	{
		// Avoid sampling between the eyes
		vec2 a = inUV.zw;
		float d = a.x - 0.5;
		if (abs(d) *a_rect.z < 1)
			a.x += (d > 0 ? 1 : -1)  / float(a_rect.z);
		outColor = vec4(texture(rgb[0], inUV.xy).rgb, texture(rgb[1], a).r);
	}
	else
		outColor = texture(rgb[0], inUV.xy).rgba;

	if (alpha == 0)
	{
		if (post_process.x > 0.001)
		{
			vec2 texel = 1.0 / vec2(rgb_rect.zw);
			outColor.rgb = cas_sharpen(outColor.rgb, inUV.xy, texel, post_process.x);
		}
		outColor.rgb = apply_color_adjust(outColor.rgb, post_process.y, post_process.z, post_process.w, brightness);
		if (do_srgb)
			outColor = sRGB_to_linear_rgba(outColor);
		outColor = outColor * scale + bias;
	}
	else if (outColor.a < 0.02)
	{
		outColor = vec4(0);
	}
	else
	{
		// When alpha == 1, rgb[0] is sRGB-encoded premultiplied linear RGB:
		// convert to linear before unpremultiplying, then apply post-processing in sRGB.
		if (do_srgb)
			outColor = sRGB_to_linear_rgba(outColor);
		outColor.rgb /= outColor.a;
		if (do_srgb)
			outColor.rgb = linear_to_sRGB_rgb(clamp(outColor.rgb, 0.0, 1.0));
		if (post_process.x > 0.001)
		{
			vec2 texel = 1.0 / vec2(rgb_rect.zw);
			outColor.rgb = mix(outColor.rgb, cas_sharpen(outColor.rgb, inUV.xy, texel, post_process.x), outColor.a);
		}
		outColor.rgb = apply_color_adjust(outColor.rgb, post_process.y, post_process.z, post_process.w, brightness);
		if (do_srgb)
			outColor = sRGB_to_linear_rgba(outColor);
		outColor = outColor * scale + bias;
		outColor.rgb *= outColor.a;
	}
}

#endif

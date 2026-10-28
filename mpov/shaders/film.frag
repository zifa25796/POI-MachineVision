#version 120
varying vec2 uv; uniform sampler2D tex; uniform float t, glitch, enabled; uniform vec2 res;
      float h(vec2 p){ return fract(sin(dot(p, vec2(12.9898,78.233))) * 43758.5453); }
      vec3 grade(vec3 c){
        float l = dot(c, vec3(.299,.587,.114));
        c = mix(vec3(l), c, .42);                       // desaturate
        c = (c - .5) * 1.18 + .5;                       // contrast
        c *= vec3(.90, 1.0, 1.10);                      // cool cast
        c = mix(c, c*c*(3.-2.*c), .25);                 // soft s-curve
        c += vec3(.0,.01,.03) * (1.-l);                 // blue shadows
        return clamp(c, 0., 1.);
      }
      void main(){
        vec2 q = uv;
        if (enabled < .5) { gl_FragColor = vec4(texture2D(tex, q).rgb, 1.); return; }
        // glitch: horizontal band tearing
        float band = floor(q.y * 24. + floor(t*30.));
        float g = glitch * step(.72, h(vec2(band, floor(t*60.))));
        q.x += g * (h(vec2(band, 3.)) - .5) * .12;
        // chromatic aberration, stronger toward the edges
        vec2 d = (q - .5);
        float ca = .0018 + dot(d,d) * .010 + glitch * .012;
        vec3 c = vec3(texture2D(tex, q + d*ca*4.).r, texture2D(tex, q).g, texture2D(tex, q - d*ca*4.).b);
        c = grade(c);
        // vignette
        float v = smoothstep(.95, .25, length(d * vec2(1.0, 1.15)));
        c *= mix(.42, 1., v);
        // grain
        c += (h(q * res + fract(t) * 91.7) - .5) * .085;
        // scanlines
        c *= .93 + .07 * sin(q.y * res.y * 1.6);
        // rolling brightness band
        c *= 1. + .025 * smoothstep(.0, .06, .06 - abs(fract(q.y - t*.07) - .5));
        gl_FragColor = vec4(c, 1.);
      }

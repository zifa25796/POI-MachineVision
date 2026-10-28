#version 120
attribute vec2 p; varying vec2 uv;
      void main(){ uv = vec2(p.x*.5+.5, .5-p.y*.5); gl_Position = vec4(p,0.,1.); }

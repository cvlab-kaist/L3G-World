// Anisotropic Gaussian splatting with degree-one spherical harmonics.
let program,
  instanceBuffer,
  uniforms = {};
function setupGL() {
  if (!gl)
    throw Error(
      "WebGL 2 is unavailable in this browser. Enable hardware acceleration or open the viewer in a current Chrome or Safari browser. Scene review and saved videos remain available.",
    );
  const vs = `#version 300 es
precision highp float;
layout(location=0) in vec2 corner;layout(location=1) in vec3 center;layout(location=2) in vec3 ca;layout(location=3) in vec3 cb;layout(location=4) in vec4 color;
layout(location=5) in vec3 sh1;layout(location=6) in vec3 sh2;layout(location=7) in vec3 sh3;
uniform mat3 worldToCamera;uniform vec3 eye;uniform vec4 intrinsics;uniform float depthScale;out vec2 uv;out vec4 rgba;
void main(){
    vec3 relative=center*depthScale-eye;
    vec3 p=worldToCamera*relative;
    uv=corner*3.;rgba=vec4(0.);
    // Reject before dividing, including NaNs, exactly at the renderer near plane.
    if(!(p.z>.01)){gl_Position=vec4(2.,2.,2.,1.);return;}
    mat3 cov=mat3(ca.x,ca.y,ca.z,ca.y,cb.x,cb.y,ca.z,cb.y,cb.z)*depthScale*depthScale;
    cov=worldToCamera*cov*transpose(worldToCamera);
    float z=p.z;
    // Match gsplat's perspective covariance guard. Offscreen near-camera centers
    // must not produce an unbounded Jacobian that covers the entire viewport.
    vec2 focal=intrinsics.xy,principal=intrinsics.zw,extent=vec2(832.,480.);
    vec2 tanFov=.5*extent/focal;
    vec2 lower=-principal/focal-.3*tanFov;
    vec2 upper=(extent-principal)/focal+.3*tanFov;
    vec2 slope=clamp(p.xy/z,lower,upper);
    vec3 jx=vec3(focal.x/z,0.,-focal.x*slope.x/z);
    vec3 jy=vec3(0.,focal.y/z,-focal.y*slope.y/z);
    float a=dot(jx,cov*jx)+.3,b=dot(jx,cov*jy),d=dot(jy,cov*jy)+.3;
    float mid=(a+d)*.5,delta=length(vec2((a-d)*.5,b));
    float l1=max(mid+delta,.1),l2=max(mid-delta,.1);
    vec2 axis=abs(b)>1e-6?normalize(vec2(b,l1-a)):(a>=d?vec2(1.,0.):vec2(0.,1.));
    vec2 offset=3.*(corner.x*sqrt(l1)*axis+corner.y*sqrt(l2)*vec2(-axis.y,axis.x));
    vec2 pixel=focal*p.xy/z+principal+offset;
    gl_Position=vec4(pixel.x/416.-1.,1.-pixel.y/240.,0.,1.);
    vec3 dir=normalize(relative);
    vec3 rgb=max(vec3(0.),color.rgb+.48860251190292*(-dir.y*sh1+dir.z*sh2-dir.x*sh3));
    rgba=vec4(rgb,color.a);
}`;
  const fs = `#version 300 es
precision highp float;in vec2 uv;in vec4 rgba;out vec4 frag;void main(){float power=dot(uv,uv);if(power>9.)discard;float alpha=min(.99,rgba.a*exp(-.5*power));if(alpha<1./255.)discard;frag=vec4(rgba.rgb*alpha,alpha);}`;
  const shader = (type, src) => {
    let s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
      throw Error(gl.getShaderInfoLog(s));
    return s;
  };
  program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, vs));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
    gl.STATIC_DRAW,
  );
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
  instanceBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, instanceBuffer);
  for (const [loc, size, offset] of [
    [1, 3, 0],
    [2, 3, 3],
    [3, 3, 6],
    [4, 4, 9],
    [5, 3, 13],
    [6, 3, 16],
    [7, 3, 19],
  ]) {
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 88, offset * 4);
    gl.vertexAttribDivisor(loc, 1);
  }
  for (const key of ["worldToCamera", "eye", "intrinsics", "depthScale"])
    uniforms[key] = gl.getUniformLocation(program, key);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0, 0, 0, 1);
}
function render(now) {
  if (!points || !camera || !glReady) return;
  let count = points.length / 22;
  if (now - lastSort < 40) return;
  lastSort = now;
  let depth = new Float32Array(count);
  for (let i = 0; i < count; i++)
    depth[i] =
      points[i * 22] * camera[0][2] +
      points[i * 22 + 1] * camera[1][2] +
      points[i * 22 + 2] * camera[2][2];
  let order = Array.from({ length: count }, (_, i) => i);
  order.sort((a, b) => depth[b] - depth[a]);
  let sorted = new Float32Array(points.length);
  order.forEach((i, j) =>
    sorted.set(points.subarray(i * 22, i * 22 + 22), j * 22),
  );
  gl.bindBuffer(gl.ARRAY_BUFFER, instanceBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, sorted, gl.DYNAMIC_DRAW);
  gl.useProgram(program);
  gl.uniformMatrix3fv(
    uniforms.worldToCamera,
    false,
    new Float32Array(camera.slice(0, 3).flatMap((r) => r.slice(0, 3))),
  );
  gl.uniform3fv(
    uniforms.eye,
    new Float32Array(camera.slice(0, 3).map((r) => r[3])),
  );
  gl.uniform4f(uniforms.intrinsics, K[0][0], K[1][1], K[0][2], K[1][2]);
  gl.uniform1f(uniforms.depthScale, memoryScale);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
  needDraw = false;
  if (count) previewMessage("");
  drawMap();
}

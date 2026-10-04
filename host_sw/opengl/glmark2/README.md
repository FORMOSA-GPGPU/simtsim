# glmark2 scene port

The three binaries render one deterministic 640x480 frame from the supported
glmark2 scenes and write a PNG without benchmark annotation.

Build and load the OpenGL runner helpers:

```bash
cmake --build build
source build/bin/gpusimgl
```

Render the baseline scenes with their built-in defaults:

```bash
swrast-gl ./build/bin/glmark2_shading gouraud shading-swrast.png
gpusim-gl ./build/bin/glmark2_shading gouraud shading-gpusim.png

swrast-gl ./build/bin/glmark2_pulsar pulsar-swrast.png
gpusim-gl ./build/bin/glmark2_pulsar pulsar-gpusim.png

swrast-gl ./build/bin/glmark2_texture texture-swrast.png
gpusim-gl ./build/bin/glmark2_texture texture-gpusim.png
```

Shading accepts `gouraud`, `blinn`, `phong`, or `cel` as its first argument
and an optional output path as its second argument. `blinn` selects glmark2's
`blinn-phong-inf` mode.

```bash
gpusim-gl ./build/bin/glmark2_shading blinn blinn.png
gpusim-gl ./build/bin/glmark2_shading phong phong.png
gpusim-gl ./build/bin/glmark2_shading cel cel.png
```

Without arguments, shading defaults to `gouraud` and writes `shading.png`.
Without an output argument, pulsar writes `pulsar.png`.
Without an output argument, texture writes `texture.png`.

Shading uses glmark2's default `model=cat:shading=gouraud`. Pulsar uses the
baseline `quads=1:texture=false:light=false` with a fixed elapsed time of one
second. Texture uses the baseline
`model=cube:texture=crate-base:texture-filter=nearest:texgen=false` with a
fixed elapsed time of one second. The glmark2 assets are distributed under the
terms in `COPYING.glmark2`.

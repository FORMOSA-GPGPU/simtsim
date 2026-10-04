# Commands
## gaussian
```bash
./build/bin/gaussian -q -f host_sw/opencl/rodinia/gaussian/matrix33.txt
```

## kmeans
```bash
./build/bin/kmeans -f100 -p100
```

## nn
```bash
./build/bin/nn host_sw/opencl/rodinia/nn/filelist.txt
```

## bfs
```bash
./build/bin/bfs host_sw/opencl/rodinia/bfs/graph4k.txt
./build/bin/bfs host_sw/opencl/rodinia/bfs/graph32.txt
```

## streamcluster
```bash
./build/bin/streamcluster 10 20 256 65536 65536 1000 none output.txt 1 -t gpu -d 0
```

## hybridsort
```bash
./build/bin/hybridsort r
```

## lud
```bash
./build/bin/lud -s 256 -v
```

## hotspot3D
```bash
./build/bin/hotspot3D 64 8 1 host_sw/opencl/rodinia/hotspot3D/power_64x8 host_sw/opencl/rodinia/hotspot3D/temp_64x8 output.out
./build/bin/hotspot3D 512 8 100 host_sw/opencl/rodinia/hotspot3D/power_512x8 host_sw/opencl/rodinia/hotspot3D/temp_512x8 output.out
```

## lavaMD
```bash
./build/bin/lavaMD -boxes1d 4
```

## srad
```bash
./build/bin/srad 1 0.5 16 16
```

## nw
```bash
./build/bin/nw 16 10
./build/bin/nw 2048 10
```

## Accumulate kernel time
```
awk -F':' '/kernel_time/ {sum += $2} END {print "Total kernel_time:", sum}'
```

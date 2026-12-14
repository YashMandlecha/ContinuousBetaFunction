## Bounded device tiles for shifted rectangular compact determinants and
## physical heat marks. Geometry is evaluated once per point tile.
const
  compactModeTile = 512
  compactAgeTile = 128
  compactThreads = 64

type Modes = ptr UncheckedArray[CompactMode]

{.push checks: off, stackTrace: off, lineTrace: off.}
proc compactModeKernel(momentum: Reals; modes: Modes; logs: Reals; statuses: Ints;
                       count, clover, centered: cint; gauge, flow, energy: float64)
    {.hippoGlobal.} =
  let row = (blockIdx.x*blockDim.x+threadIdx.x).cint
  if row >= count: return
  makeCompactMode(cast[Reals](addr momentum[4*row]), gauge, flow, energy,
                  clover != 0, centered != 0, modes[row])
  statuses[row] = modes[row].status
  logs[row] = (if modes[row].status == 0: modes[row].logDet else: 0)

proc compactTimeKernel(modes: Modes; times, trace: Reals; rows, ages, centered: cint)
    {.hippoGlobal.} =
  let index = (blockIdx.x*blockDim.x+threadIdx.x).cint
  if index >= rows*ages: return
  let row = index div ages
  let j = index mod ages
  trace[index] = compactTime(addr modes[row], times[j], centered != 0)
{.pop.}

proc compactSpectralGpu(rows, nt: int; clover, centered: cint; gauge, flow, energy: float64;
                        momentum, times, logs, trace: Reals): cint =
  var stream: HipStream
  var modes: Modes
  var momenta, ages, logDet, grid: Reals
  var statuses: Ints
  defer:
    if stream != nil: discard hipStreamSynchronize(stream)
    if modes != nil: discard hipFree(modes)
    if momenta != nil: discard hipFree(momenta)
    if ages != nil: discard hipFree(ages)
    if logDet != nil: discard hipFree(logDet)
    if grid != nil: discard hipFree(grid)
    if statuses != nil: discard hipFree(statuses)
    if stream != nil: discard hipStreamDestroy(stream)
  template checked(call: untyped) =
    if call != hipSuccess: return 3
  template alloc(buffer: untyped; count, element: untyped) =
    checked hipMalloc(cast[ptr pointer](addr buffer), csize_t(count*sizeof(element)))
  checked hipStreamCreateWithFlags(addr stream, hipStreamNonBlocking)
  alloc(modes, compactModeTile, CompactMode)
  alloc(momenta, 4*compactModeTile, float64)
  alloc(ages, compactAgeTile, float64)
  alloc(logDet, compactModeTile, float64)
  alloc(grid, compactModeTile*compactAgeTile, float64)
  alloc(statuses, compactModeTile, cint)
  var hostStatus: array[compactModeTile, cint]
  var hostTrace = newSeq[float64](compactModeTile*compactAgeTile)
  for i in countup(0, rows-1, compactModeTile):
    let count = cint(min(compactModeTile, rows-i))
    checked hipMemcpyAsync(momenta, addr momentum[4*i], csize_t(count*4*sizeof(float64)),
                           hipMemcpyHostToDevice, stream)
    let blocks = uint32((count+compactThreads-1) div compactThreads)
    checked hippoLaunchKernel(compactModeKernel, newDim3(blocks), newDim3(compactThreads), 0,
      stream, hippoArgs(momenta, modes, logDet, statuses, count, clover, centered, gauge, flow, energy))
    checked hipMemcpyAsync(addr logs[i], logDet, csize_t(count*sizeof(float64)),
                           hipMemcpyDeviceToHost, stream)
    checked hipMemcpyAsync(addr hostStatus[0], statuses, csize_t(count*sizeof(cint)),
                           hipMemcpyDeviceToHost, stream)
    checked hipStreamSynchronize(stream)
    for row in 0..<int(count):
      if hostStatus[row] != 0: return hostStatus[row]
    for j in countup(0, nt-1, compactAgeTile):
      let slots = cint(min(compactAgeTile, nt-j))
      let cells = count*slots
      checked hipMemcpyAsync(ages, addr times[j], csize_t(slots*sizeof(float64)),
                             hipMemcpyHostToDevice, stream)
      let grids = uint32((cells+compactThreads-1) div compactThreads)
      checked hippoLaunchKernel(compactTimeKernel, newDim3(grids), newDim3(compactThreads),
        0, stream, hippoArgs(modes, ages, grid, count, slots, centered))
      checked hipMemcpyAsync(addr hostTrace[0], grid, csize_t(cells*sizeof(float64)),
                             hipMemcpyDeviceToHost, stream)
      checked hipStreamSynchronize(stream)
      for row in 0..<int(count):
        copyMem(addr trace[(i+row)*nt+j], addr hostTrace[row*int(slots)],
                 int(slots)*sizeof(float64))
  0

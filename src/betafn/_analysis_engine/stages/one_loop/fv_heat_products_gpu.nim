## FP64 finite heat and stationary-primitive projections. Both paths return
## one signed coefficient per retained time and feature with fixed sum order.
import std/locks
import gfrg_hip

const
  tile = 16
  localChunk = 512
  treeChunk = 256

type
  Doubles = ptr UncheckedArray[float64]
  Workspace = object
    device: cint
    stream: HipStream
    arena: Doubles
    capacity: int

proc heatExp(x: float64): float64 {.importcpp: "exp(@)", header: "<math.h>".}
proc heatExpm1(x: float64): float64 {.importcpp: "expm1(@)", header: "<math.h>".}

proc heatTables(nm, nt: cint; rate, measure, times, heat, primitive: Doubles) {.hippoGlobal.} =
  let
    m = int(blockIdx.x * blockDim.x + threadIdx.x)
    t = int(blockIdx.y)
  if m < nm and t < nt:
    let
      x = 2.0 * rate[m] * times[t]
      damp = heatExp(-x)
      i = t * int(nm) + m
      phi = if x == 0.0: 1.0
            elif x < 0.5: -heatExpm1(-x) / x
            else: (1.0 - damp) / x
    heat[i] = measure[m] * damp
    primitive[i] = measure[m] * phi

proc treeParts(nm, nt, nf: cint; rate, measure, times, features, partial: Doubles) {.hippoGlobal.} =
  hippoShared:
    var sums: array[treeChunk, float64]
  let
    lane = int(threadIdx.x)
    part = int(blockIdx.x)
    m = part * treeChunk + lane
    t = int(blockIdx.y)
    heat = if m < nm: heatExp(-2.0 * times[t] * rate[m]) * measure[m] else: 0.0
  for f in 0..<int(nf):
    sums[lane] = if m < nm: heat * features[m * int(nf) + f] else: 0.0
    hipSyncthreads()
    var stride = treeChunk div 2
    while stride > 0:
      if lane < stride: sums[lane] = sums[lane] + sums[lane + stride]
      hipSyncthreads()
      stride = stride shr 1
    if lane == 0:
      partial[(part * int(nt) + t) * int(nf) + f] = sums[0]
    hipSyncthreads()

proc localParts(nm, nt, nf: cint; table, features, partial: Doubles) {.hippoGlobal.} =
  hippoShared:
    var weights, values: array[tile, array[tile, float64]]
  let
    x = int(threadIdx.x)
    y = int(threadIdx.y)
    f = int(blockIdx.x) * tile + x
    t = int(blockIdx.y) * tile + y
    part = int(blockIdx.z)
    first = part * localChunk
    last = min(first + localChunk, int(nm))
  var
    total = 0.0
    m = first
  while m < last:
    weights[y][x] = if t < nt and m + x < nm: table[t * int(nm) + m + x] else: 0.0
    values[y][x] = if f < nf and m + y < nm: features[(m + y) * int(nf) + f] else: 0.0
    hipSyncthreads()
    for k in 0..<tile:
      total = total + weights[y][k] * values[k][x]
    hipSyncthreads()
    m += tile
  if f < nf and t < nt:
    partial[(part * int(nt) + t) * int(nf) + f] = total

proc finish(parts: cint; cells: int; partial, output: Doubles) {.hippoGlobal.} =
  let i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)
  if i < cells:
    var total = 0.0
    for j in 0..<int(parts):
      total = total + partial[j * cells + i]
    output[i] = total

var
  workspace = Workspace(device: -1)
  workspaceLock: Lock
initLock(workspaceLock)

proc registerExit(callback: proc() {.cdecl.}): cint {.importc: "atexit", header: "<stdlib.h>".}

proc closeWorkspace() {.cdecl.} =
  if workspace.device >= 0 and hipSetDevice(workspace.device) == hipSuccess:
    if workspace.arena != nil: discard hipFree(workspace.arena)
    if workspace.stream != nil: discard hipStreamDestroy(workspace.stream)

func ceiling(n, divisor: int): int {.inline.} = (n - 1) div divisor + 1

proc fv_heat_products_hip*(nm, nt, nh, np: cint;
    rates, measure, times, hfeatures, pfeatures, hout, pout: Doubles): cint {.exportc, cdecl.} =
  if nm < 1 or nt < 1 or nt > 65535 or nh < 1 or np < 0 or
      rates == nil or measure == nil or times == nil or hfeatures == nil or hout == nil or
      (np > 0 and (pfeatures == nil or pout == nil)):
    return hipErrorInvalidValue
  let
    modes = int(nm)
    nodes = int(nt)
    parts = cint(ceiling(modes, if np > 0: localChunk else: treeChunk))
    tableSize = if np > 0: modes * nodes else: 0
    cells = nodes * int(max(nh, np))
    heatFeatures = modes * int(nh)
    primFeatures = modes * int(np)
    maxElements = high(int) div sizeof(float64)
    base = 2 * modes + nodes + 2 * tableSize
  if heatFeatures > maxElements - base or primFeatures > maxElements - base - heatFeatures:
    return hipErrorInvalidValue
  let inputSize = base + heatFeatures + primFeatures
  if cells > (maxElements - inputSize) div (1 + int(parts)) or
      ceiling(cells, treeChunk) > int(high(cint)):
    return hipErrorInvalidValue
  let required = inputSize + cells * (1 + int(parts))

  acquire(workspaceLock)
  defer: release(workspaceLock)
  template check(call: untyped) =
    let status = call
    if status != hipSuccess:
      # A failed launch/copy may leave earlier transfers using the caller's arrays.
      if workspace.stream != nil: discard hipStreamSynchronize(workspace.stream)
      return status

  var device: cint
  check hipGetDevice(addr device)
  if workspace.stream == nil:
    check hipStreamCreateWithFlags(addr workspace.stream, hipStreamNonBlocking)
    # Register after HIP initializes, so cleanup runs before runtime teardown.
    if registerExit(closeWorkspace) != 0:
      discard hipStreamDestroy(workspace.stream)
      workspace.stream = nil
      return hipErrorOutOfMemory
    workspace.device = device
  elif device != workspace.device:
    var invalidDevice {.importc: "hipErrorInvalidDevice", header: "<hip/hip_runtime.h>".}: cint
    return invalidDevice

  if required > workspace.capacity:
    if workspace.arena != nil: check hipFree(workspace.arena)
    workspace.arena = nil
    workspace.capacity = 0
    check hipMalloc(cast[ptr pointer](addr workspace.arena), csize_t(required * sizeof(float64)))
    workspace.capacity = required

  template offset(p: Doubles; n: int): Doubles = cast[Doubles](addr p[n])
  let
    r = workspace.arena
    mu = offset(r, modes)
    ts = offset(mu, modes)
    hf = offset(ts, nodes)
    pf = offset(hf, heatFeatures)
    ht = offset(pf, primFeatures)
    pt = offset(ht, tableSize)
    partial = offset(pt, tableSize)
    output = offset(partial, int(parts) * cells)
    stream = workspace.stream
    threads = newDim3(treeChunk)

  template upload(dst, src: Doubles; n: int) =
    check hipMemcpyAsync(dst, src, csize_t(n * sizeof(float64)), hipMemcpyHostToDevice, stream)
  upload(r, rates, modes)
  upload(mu, measure, modes)
  upload(ts, times, nodes)
  upload(hf, hfeatures, heatFeatures)
  if np > 0:
    upload(pf, pfeatures, primFeatures)
    check hippoLaunchKernel(heatTables, newDim3(uint32(ceiling(modes, treeChunk)), uint32(nt)),
      threads, 0, stream, hippoArgs(nm, nt, r, mu, ts, ht, pt))

  for primitive in 0..ord(np > 0):
    let
      nf = if primitive == 1: np else: nh
      count = nodes * int(nf)
    if np > 0:
      let
        table = if primitive == 1: pt else: ht
        features = if primitive == 1: pf else: hf
        grid = newDim3(uint32(ceiling(int(nf), tile)), uint32(ceiling(nodes, tile)), uint32(parts))
      check hippoLaunchKernel(localParts, grid, newDim3(tile, tile), 0, stream,
        hippoArgs(nm, nt, nf, table, features, partial))
    else:
      check hippoLaunchKernel(treeParts, newDim3(uint32(parts), uint32(nt)), threads, 0, stream,
        hippoArgs(nm, nt, nf, r, mu, ts, hf, partial))
    check hippoLaunchKernel(finish, newDim3(uint32(ceiling(count, treeChunk))), threads, 0, stream,
      hippoArgs(parts, count, partial, output))
    let target = if primitive == 1: pout else: hout
    check hipMemcpyAsync(target, output, csize_t(count * sizeof(float64)), hipMemcpyDeviceToHost, stream)
  check hipStreamSynchronize(stream)
  return hipSuccess

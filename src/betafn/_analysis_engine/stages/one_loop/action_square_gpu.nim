## FP64 GG for Wilson flow and the tree-level LW gauge action.
## The signed site gather follows A/round_05_composition/gpu_action_square.
## Hippo-style kernels replace the validated HIP C++ implementation in 2367cc84.
import std/[algorithm, math]
import gfrg_hip, action_square_symbols

const
  threads = 128
  tileLimit = 8192
  heatChunk = 8*threads
  sites = 4
  workers = 256
  waves = workers div 32
  fftError = 10000
  fftHeader = "<hipfft/hipfft.h>"
  hipHeader = "<hip/hip_runtime.h>"

type
  Data[T] = ptr UncheckedArray[T]
  Grid {.bycopy.} = object
    n, width, stride, phaseOffset: array[4, cint]
    modes: cint
  Point* {.bycopy.} = object
    x: array[4, cint]
  Complex {.importcpp: "hipfftDoubleComplex", header: fftHeader, bycopy.} = object
    x, y: cdouble
  Segment {.bycopy.} = object
    weight: float64
    first, stop: cint
  Plan {.importcpp: "hipfftHandle", header: fftHeader.} = pointer

proc fftPlan(plan: ptr Plan, n, batch: cint): cint {.importcpp: "hipfftPlan1d(#, #, HIPFFT_Z2Z, #)", header: fftHeader.}
proc fftStream(plan: Plan, stream: HipStream): cint {.importcpp: "hipfftSetStream(@)", header: fftHeader.}
proc fftExec(plan: Plan, input, output: Data[Complex], direction: cint): cint {.importcpp: "hipfftExecZ2Z(@)", header: fftHeader.}
proc fftDestroy(plan: Plan): cint {.importcpp: "hipfftDestroy(@)", header: fftHeader.}
proc sharedLimit(value: ptr cint, device: cint): cint {.importcpp: "hipDeviceGetAttribute(#, hipDeviceAttributeMaxSharedMemoryPerBlock, #)", header: hipHeader.}
proc hipErrorText(code: cint): cstring {.importcpp: "const_cast<char*>(hipGetErrorString(static_cast<hipError_t>(#)))", header: hipHeader.}
proc fused(x,y,z: float64): float64 {.importcpp: "fma(@)", header: hipHeader.}
proc shuffle(x: float64, shift: cint): float64 {.importcpp: "__shfl_down(#, #, 32)", header: hipHeader.}
proc deviceExp(x: float64): float64 {.importcpp: "exp(@)", header: hipHeader.}

template offset[T](p: Data[T], i: SomeInteger): Data[T] =
  cast[Data[T]](addr p[i])

template globalIndex: untyped = (blockIdx.x*blockDim.x+threadIdx.x).cint

template loadMode(grid, phase, index, mode: untyped) =
  block:
    var h {.noinit.}: array[4,float64]
    for j in 0..<4:
      h[j] = 2.0*phase[grid.phaseOffset[j]+index div grid.stride[j] mod grid.width[j]].x
    fillGGMode(mode,h)

proc makeSymbols(g: Grid, phase: Data[Complex], packed, rates: Data[float64]) {.hippoGlobal.} =
  let i = globalIndex
  if i >= g.modes: return
  var mode {.noinit.}: GGMode
  if i != 0: loadMode(g,phase,i,mode)
  rates[i] = if i == 0: 0.0 else: 2.0*mode.rate
  var k = i.int
  for a in 0..<4:
    for b in a..<4:
      packed[k] = if i == 0: 0.0 else: ggMark(mode,a.cint,b.cint,0)
      k = k + g.modes

proc addMarks(g: Grid, phase: Data[Complex], a,b: cint, kinds: Data[cint], channels: cint,
              weights, amplitudes: Data[float64]) {.hippoGlobal.} =
  let i = globalIndex
  if i == 0 or i >= g.modes: return
  var mode {.noinit.}: GGMode
  loadMode(g,phase,i,mode)
  for c in 0..<channels:
    amplitudes[c.int*g.modes+i] = amplitudes[c.int*g.modes+i] + weights[i]*ggMark(mode,a,b,kinds[c])

proc extendAxis(src: Data[float64], dst: Data[Complex], length: int, n,stride: cint,
                odd,adjoint: bool, phase: Data[Complex]) {.hippoGlobal.} =
  let id = blockIdx.x.int*blockDim.x.int+threadIdx.x.int
  if id >= length: return
  let m = n div 2
  let k = (id mod n).cint
  let pencil = id div n
  let base = pencil div stride*(m+1)*stride+pencil mod stride
  var re, im = 0.0
  if adjoint:
    if k < (if odd: m else: m+1): re = src[base+k.int*stride]
  else:
    let index = min(k,n-k)
    re = src[base+index.int*stride]
    if odd:
      if k != 0 and 2*k.int != n:
        im = re*phase[index].y*(if k<=m: -1.0 else: 1.0)
      re = re * phase[index].x
  dst[id].x = re
  dst[id].y = im

proc foldAxis(src: Data[Complex], dst: Data[float64], modes,n,stride: cint,
              odd,adjoint: bool, scale: float64, phase: Data[Complex]) {.hippoGlobal.} =
  let i = globalIndex
  if i >= modes: return
  let m = n div 2
  let k = i div stride mod (m+1)
  let pencil = i div stride div (m+1)*stride+i mod stride
  let z = src[pencil.int*n+k]
  var value = z.x
  if adjoint:
    if odd: value = if k == 0: 0.0 else: z.x*phase[k].x-z.y*phase[k].y
    if k != 0 and 2*k.int != n: value = value * 2.0
  elif odd and k == m: value = 0.0
  dst[i] = value*scale

proc lineValue(g: Grid, packed: Data[float64], key: Data[cint], p: Point): float64 {.hippoDeviceInline.} =
  var flat = 0.cint
  var sign = 1.cint
  for axis in 0..<4:
    let n = g.n[axis]
    let parity = key[axis+5]
    var x = p.x[axis]+key[axis+1]+parity div 2
    if x < 0 or x >= n: x = (x mod n+n) mod n
    if parity == 1:
      if x > (n-1) div 2:
        sign = -sign
        x = n-1-x
      elif 2*x == n-1: sign = 0
    else: x = min(x,n-x)
    flat = flat*g.width[axis]+x
  return sign.float64*packed[key[0].int*g.modes+flat]

proc gather(g: Grid, packed: Data[float64], keys: Data[cint], points: Data[Point],
            count: cint, lines: Data[float64]) {.hippoGlobal.} =
  let i = globalIndex
  if i < count:
    let row = blockIdx.y.int
    lines[row*count+i] = lineValue(g,packed,keys.offset(9*row),points[i])

proc stencilRows(lines: Data[float64], starts, columns: Data[cint], values: Data[float64],
                 count: cint, terms: Data[float64]) {.hippoGlobal.} =
  let i = globalIndex
  if i < count:
    let row = blockIdx.y.int
    var inner = 0.0
    for j in starts[row]..<starts[row+1]:
      inner = inner + values[j]*lines[columns[j].int*count+i]
    terms[row*count+i] = lines[row*count+i]*inner

proc scatter(terms: Data[float64], rows,count: cint, addresses: Data[cint],
             mass: Data[float64], factor: float64, field: Data[float64]) {.hippoGlobal.} =
  let i = globalIndex
  if i < count:
    var sum = 0.0
    for row in 0..<rows: sum = sum + terms[row.int*count+i]
    field[addresses[i]] = factor*mass[i]*sum

proc sharedBubble(g: Grid, packed: Data[float64], keys: Data[cint], points: Data[Point],
                  addresses: Data[cint], masses: Data[float64], pairs: Data[uint32],
                  segments: Data[Segment], nsegments,rows,count: cint, factor: float64,
                  field: Data[float64]) {.hippoGlobal.} =
  let lines = hippoDynamicShared(float64)
  var parts {.hippoShared.}: array[sites*waves,float64]
  let tid = threadIdx.x.cint
  let first = blockIdx.x.cint*sites
  let lane = tid mod 32
  let wave = tid div 32
  var r = tid
  while r < rows:
    for s in 0..<sites:
      lines[s*rows+r] = if first+s < count: lineValue(g,packed,keys.offset(9*r),points[first+s]) else: 0.0
    r = r + workers
  hipSyncthreads()
  var sum {.noinit.}: array[sites,float64]
  for s in 0..<sites: sum[s] = 0.0
  var j = wave
  while j < nsegments:
    let segment = segments[j]
    var inner {.noinit.}: array[sites,float64]
    for s in 0..<sites: inner[s] = 0.0
    var e = segment.first+lane
    while e < segment.stop:
      let pair = pairs[e]
      let a = int32(pair shr 16)
      let b = int32(pair and 0xffff)
      for s in 0..<sites: inner[s] = fused(lines[s*rows+a],lines[s*rows+b],inner[s])
      e = e + 32
    for s in 0..<sites: sum[s] = fused(segment.weight,inner[s],sum[s])
    j = j + waves
  for s in 0..<sites:
    var shift = 16.cint
    while shift > 0:
      sum[s] = sum[s] + shuffle(sum[s],shift)
      shift = shift div 2
    if lane == 0: parts[s*waves+wave] = sum[s]
  hipSyncthreads()
  if tid < sites and first+tid < count:
    var total = 0.0
    for w in 0..<waves: total = total + parts[tid*waves+w]
    field[addresses[first+tid]] = (factor*masses[first+tid])*total

template reduceBlock(values,lane: untyped) =
  block:
    var step = threads div 2
    while step > 0:
      hipSyncthreads()
      if lane < step: values[lane] = values[lane] + values[lane+step]
      step = step div 2

proc heatPartials(rates,amplitudes,times: Data[float64], modes,channels,batch,groups: cint,
                  partial: Data[float64]) {.hippoGlobal.} =
  let lane = threadIdx.x.cint
  let first = blockIdx.x.int*heatChunk
  var heat {.noinit.}: array[8,float64]
  var shared {.hippoShared.}: array[threads,float64]
  for i in 0..<8:
    let m = first+i*threads+lane
    heat[i] = if m < modes: deviceExp(-rates[m]*times[blockIdx.y]) else: 0.0
  for c in 0..<channels:
    var sum = 0.0
    for i in 0..<8:
      let m = first+i*threads+lane
      if m < modes: sum = sum + amplitudes[c.int*modes+m]*heat[i]
    shared[lane] = sum
    reduceBlock(shared,lane)
    if lane == 0: partial[(c.int*batch+blockIdx.y.int)*groups+blockIdx.x.int] = shared[0]
    hipSyncthreads()

proc heatTotal(partial: Data[float64], groups: cint, times: Data[float64], batch: cint,
               count,first: int, output: Data[float64]) {.hippoGlobal.} =
  let lane = threadIdx.x.cint
  let time = blockIdx.x.int
  let channel = blockIdx.y.int
  var j = lane
  var sum = 0.0
  while j < groups:
    sum = sum + partial[(channel*batch+time)*groups+j]
    j = j + threads
  var shared {.hippoShared.}: array[threads,float64]
  shared[lane] = sum
  reduceBlock(shared,lane)
  if lane == 0: output[channel*count+first+time] = (shared[0]*times[time])*times[time]

type
  Buffer[T] = object
    data: Data[T]
    capacity: int
  Buffers = object
    phase, pencil: Buffer[Complex]
    packed, field, rates, amps, masses, values, scratch, times, output: Buffer[float64]
    kinds, keys, addresses, starts, columns: Buffer[cint]
    points: Buffer[Point]
    pairs: Buffer[uint32]
    segments: Buffer[Segment]
  Product = tuple[weight: float64, indices: uint32]
  Context = object
    grid: Grid
    stream: HipStream
    plans: array[4,Plan]
    ownsPlan: array[4,bool]
    channels, sharedBytes: cint
    hostPhase: seq[Complex]
    order: seq[Product]
    pairs: seq[uint32]
    segments: seq[Segment]
    device: Buffers

template check(call: untyped) =
  block:
    let status = call
    if status != hipSuccess: return status

template checkFFT(call: untyped) =
  block:
    let status = call
    if status != 0: return fftError + status

proc reserve[T](buf: var Buffer[T], count: int): cint =
  if count <= buf.capacity: return 0
  if buf.data != nil:
    check hipFree(buf.data)
    buf.data = nil
    buf.capacity = 0
  check hipMalloc(cast[ptr pointer](addr buf.data), csize_t(count*sizeof(T)))
  buf.capacity = count

proc upload[T](buf: var Buffer[T], data: pointer, count: int, stream: HipStream): cint =
  check buf.reserve(count)
  if count > 0:
    return hipMemcpyAsync(buf.data, data, csize_t(count*sizeof(T)), hipMemcpyHostToDevice, stream)

proc close(c: ptr Context) =
  if c == nil: return
  if c.stream != nil: discard hipStreamSynchronize(c.stream)
  for i in 0..<4:
    if c.ownsPlan[i]: discard fftDestroy(c.plans[i])
  for _,buf in fieldPairs(c.device):
    if buf.data != nil: discard hipFree(buf.data)
  if c.stream != nil: discard hipStreamDestroy(c.stream)
  reset(c[])
  dealloc(c)

func blocks(n: int): uint32 = uint32(1 + (n-1) div threads)

proc transform(c: ptr Context, field: Data[float64], a,b: cint, adjoint: bool): cint =
  ## The last slot of each odd position axis is padded with zero. The
  ## transpose applies the frequency multiplicity at DC and the Nyquist seam.
  for step in 0..<4:
    let axis = if adjoint: 3-step else: step
    let n = c.grid.n[axis]
    let stride = c.grid.stride[axis]
    let odd = a != b and (a == axis or b == axis)
    let length = (c.grid.modes div c.grid.width[axis]).int*n
    let phases = c.device.phase.data.offset(c.grid.phaseOffset[axis])
    check hippoLaunchKernel(extendAxis, newDim3(blocks(length)), newDim3(threads), 0, c.stream,
      hippoArgs(field,c.device.pencil.data,length,n,stride,odd,adjoint,phases))
    checkFFT fftExec(c.plans[axis],c.device.pencil.data,c.device.pencil.data,
                     if adjoint: -1.cint else: 1.cint)
    let scale = (if a != b and step == 3: -1.0 else: 1.0)/n.float64
    check hippoLaunchKernel(foldAxis, newDim3(blocks(c.grid.modes)), newDim3(threads), 0, c.stream,
      hippoArgs(c.device.pencil.data,field,c.grid.modes,n,stride,odd,adjoint,scale,phases))

proc fv_gg_device_create*(shape,kinds: Data[cint], channels: cint, handle: ptr pointer): cint =
  if handle == nil: return hipErrorInvalidValue
  handle[] = nil
  if shape == nil or kinds == nil or channels <= 0: return hipErrorInvalidValue
  let c = create(Context)
  if c == nil: return hipErrorOutOfMemory
  defer:
    if handle[] == nil: close(c)
  var modes = 1
  var nphase = 0
  for j in countdown(3,0):
    if shape[j] < 2 or modes > int(high(cint)) div (shape[j] div 2+1):
      return hipErrorInvalidValue
    c.grid.n[j] = shape[j]
    c.grid.width[j] = shape[j] div 2+1
    c.grid.stride[j] = modes.cint
    modes *= c.grid.width[j]
    c.grid.phaseOffset[j] = nphase.cint
    nphase += c.grid.width[j]
  c.channels = channels
  c.grid.modes = modes.cint
  var device: cint
  check hipGetDevice(addr device)
  check sharedLimit(addr c.sharedBytes,device)
  check hipStreamCreateWithFlags(addr c.stream,hipStreamNonBlocking)
  c.hostPhase.setLen(nphase)
  var longest = 0
  for axis in 0..<4:
    let n = shape[axis]
    let batch = modes div c.grid.width[axis]
    for k in 0..<c.grid.width[axis]:
      let angle = PI*k.float64/n.float64
      c.hostPhase[c.grid.phaseOffset[axis]+k].x = sin(angle)
      c.hostPhase[c.grid.phaseOffset[axis]+k].y = cos(angle)
    longest = max(longest,batch*n)
    for prior in 0..<axis:
      if shape[prior] == n:
        c.plans[axis] = c.plans[prior]
        break
    if c.plans[axis] == nil:
      checkFFT fftPlan(addr c.plans[axis],n,batch.cint)
      c.ownsPlan[axis] = true
      checkFFT fftStream(c.plans[axis],c.stream)
  check c.device.phase.upload(addr c.hostPhase[0],nphase,c.stream)
  check c.device.kinds.upload(kinds,channels,c.stream)
  check c.device.pencil.reserve(longest)
  check c.device.packed.reserve(10*modes)
  check c.device.field.reserve(modes)
  check c.device.rates.reserve(modes)
  check c.device.amps.reserve(channels*modes)
  check hipMemsetAsync(c.device.amps.data,0,csize_t(channels*modes*sizeof(float64)),c.stream)
  check hippoLaunchKernel(makeSymbols,newDim3(blocks(modes)),newDim3(threads),0,c.stream,
    hippoArgs(c.grid,c.device.phase.data,c.device.packed.data,c.device.rates.data))
  var first = 0
  for a in 0.cint..<4:
    for b in a..<4:
      check transform(c,c.device.packed.data.offset(first),a,b,false)
      first += modes
  check hipStreamSynchronize(c.stream)
  handle[] = c

proc prepareProducts(c: ptr Context, rows: cint, starts,columns: Data[cint],
                     values: Data[float64], nnz: cint): cint =
  c.order.setLen(nnz)
  for row in 0..<rows:
    for j in starts[row]..<starts[row+1]:
      c.order[j] = (values[j],(row.uint32 shl 16) or columns[j].uint32)
  c.order.sort()
  c.pairs.setLen(nnz)
  c.segments.setLen(0)
  var i = 0.cint
  while i < nnz:
    let first = i
    let weight = c.order[i].weight
    while i < nnz and i-first < 256 and c.order[i].weight == weight:
      c.pairs[i] = c.order[i].indices
      inc i
    c.segments.add Segment(weight:weight,first:first,stop:i)
  if nnz > 0:
    check c.device.pairs.upload(addr c.pairs[0],nnz,c.stream)
    check c.device.segments.upload(addr c.segments[0],c.segments.len,c.stream)

proc fv_gg_device_sector*(handle: pointer, a,b: cint, keys: Data[cint], points: Data[Point],
                         addresses: Data[cint], masses: Data[float64], factor: float64,
                         count,rows: cint, starts,columns: Data[cint], nnz: cint,
                         values: Data[float64]): cint =
  if handle == nil or count < 0 or rows <= 0 or nnz < 0: return hipErrorInvalidValue
  if count == 0: return 0
  let c = cast[ptr Context](handle)
  check c.device.points.upload(points,count,c.stream)
  check c.device.addresses.upload(addresses,count,c.stream)
  check c.device.masses.upload(masses,count,c.stream)
  check c.device.keys.upload(keys,9*rows,c.stream)
  check hipMemsetAsync(c.device.field.data,0,csize_t(c.grid.modes.int*sizeof(float64)),c.stream)
  let shared = sites*rows.int*sizeof(float64)
  if rows <= 65535 and shared+sites*waves*sizeof(float64) <= c.sharedBytes:
    check prepareProducts(c,rows,starts,columns,values,nnz)
    let nsegments = c.segments.len.cint
    check hippoLaunchKernel(sharedBubble,newDim3(uint32(1+(count-1) div sites)),newDim3(workers),
      shared.csize_t,c.stream,hippoArgs(c.grid,c.device.packed.data,c.device.keys.data,
        c.device.points.data,c.device.addresses.data,c.device.masses.data,c.device.pairs.data,
        c.device.segments.data,nsegments,rows,count,factor,c.device.field.data))
  else:
    check c.device.starts.upload(starts,rows+1,c.stream)
    check c.device.columns.upload(columns,nnz,c.stream)
    check c.device.values.upload(values,nnz,c.stream)
    check c.device.scratch.reserve(2*rows.int*min(count,tileLimit))
    var first = 0.cint
    while first < count:
      let tile = min(count-first,tileLimit)
      let grid = newDim3(blocks(tile),rows.uint32)
      let terms = c.device.scratch.data.offset(rows.int*tile)
      let positions = c.device.points.data.offset(first)
      let dest = c.device.addresses.data.offset(first)
      let weight = c.device.masses.data.offset(first)
      check hippoLaunchKernel(gather,grid,newDim3(threads),0,c.stream,
        hippoArgs(c.grid,c.device.packed.data,c.device.keys.data,positions,tile,c.device.scratch.data))
      check hippoLaunchKernel(stencilRows,grid,newDim3(threads),0,c.stream,
        hippoArgs(c.device.scratch.data,c.device.starts.data,c.device.columns.data,c.device.values.data,tile,terms))
      check hippoLaunchKernel(scatter,newDim3(blocks(tile)),newDim3(threads),0,c.stream,
        hippoArgs(terms,rows,tile,dest,weight,factor,c.device.field.data))
      first += tile
  check transform(c,c.device.field.data,a,b,true)
  check hippoLaunchKernel(addMarks,newDim3(blocks(c.grid.modes)),newDim3(threads),0,c.stream,
    hippoArgs(c.grid,c.device.phase.data,a,b,c.device.kinds.data,c.channels,c.device.field.data,c.device.amps.data))
  return hipStreamSynchronize(c.stream)

proc fv_gg_device_read*(handle: pointer, rates,amplitudes: Data[float64]): cint =
  let c = cast[ptr Context](handle)
  if c == nil or rates == nil or amplitudes == nil: return hipErrorInvalidValue
  let bytes = c.grid.modes.csize_t*sizeof(float64).csize_t
  check hipMemcpyAsync(rates,c.device.rates.data,bytes,hipMemcpyDeviceToHost,c.stream)
  check hipMemcpyAsync(amplitudes,c.device.amps.data,c.channels.csize_t*bytes,hipMemcpyDeviceToHost,c.stream)
  return hipStreamSynchronize(c.stream)

proc fv_gg_device_destroy*(handle: pointer) = close(cast[ptr Context](handle))

proc fv_gg_device_error*(code: cint): cstring =
  if code >= fftError: return cstring"hipFFT error (status minus 10000)"
  return hipErrorText(code)

proc fv_gg_device_direct*(rates,amplitudes,times: Data[float64], modes,channels: cint,
                         nt: csize_t, output: Data[float64]): cint =
  if modes <= 0 or channels <= 0 or channels > 65535 or nt == 0: return hipErrorInvalidValue
  let c = create(Context)
  if c == nil: return hipErrorOutOfMemory
  defer: close(c)
  check hipStreamCreateWithFlags(addr c.stream,hipStreamNonBlocking)
  let groups = 1.cint+(modes-1) div heatChunk
  let perTime = channels.int*groups
  let limit = max(1,(1 shl 20) div perTime)
  let count = nt.int
  let tile = min(count,min(limit,65535))
  check c.device.rates.upload(rates,modes,c.stream)
  check c.device.amps.upload(amplitudes,channels.int*modes,c.stream)
  check c.device.times.upload(times,count,c.stream)
  check c.device.output.reserve(count*channels)
  check c.device.scratch.reserve(perTime*tile)
  var first = 0
  while first < count:
    let batch = min(tile,count-first).cint
    let t = c.device.times.data.offset(first)
    check hippoLaunchKernel(heatPartials,newDim3(groups.uint32,batch.uint32),newDim3(threads),0,c.stream,
      hippoArgs(c.device.rates.data,c.device.amps.data,t,modes,channels,batch,groups,c.device.scratch.data))
    check hippoLaunchKernel(heatTotal,newDim3(batch.uint32,channels.uint32),newDim3(threads),0,c.stream,
      hippoArgs(c.device.scratch.data,groups,t,batch,count,first,c.device.output.data))
    first += batch
  check hipMemcpyAsync(output,c.device.output.data,csize_t(count*channels*sizeof(float64)),hipMemcpyDeviceToHost,c.stream)
  return hipStreamSynchronize(c.stream)

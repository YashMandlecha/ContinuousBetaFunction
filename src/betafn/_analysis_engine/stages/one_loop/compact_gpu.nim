## FP64 compact winding, heat and covering-sheet contractions.
## Each retained line and scramble keeps its original fixed reduction order.
import std/[locks, math]
import gfrg_hip

const lanes = 64
type
  Doubles = ptr UncheckedArray[float64]
  Ints = ptr UncheckedArray[cint]
  Shape {.bycopy.} = object
    n, off: array[4, cint]
    stride: cint

{.push checks: off, stackTrace: off, lineTrace: off.}

proc deviceLog1p(x: float64): float64 {.importc: "log1p", header: "<math.h>".}

proc deviceAbs(x: float64): float64 {.importc: "fabs", header: "<math.h>".}
proc deviceMax(x,y: float64): float64 {.importc: "fmax", header: "<math.h>".}

proc logRatio(p: array[6, float64]; x, delta: float64): float64 {.hippoDeviceInline.} =
  var value = p[5]
  var diff = 0.0
  for k in countdown(4, 0):
    diff = diff*(x+delta)+value
    value = value*x+p[k]
  deviceLog1p(delta*diff/value)

proc axial(a, b, c, r: float64; extent: cint; angle: float64; primed: bool): float64 {.hippoDeviceInline.} =
  let s = a+b+c
  let q = s+r*(a*a+b*b+c*c)
  let h = 1+r*s
  let e2 = a*b+b*c+c*a
  let e3 = a*b*c
  let rr = r*r
  let r3 = rr*r
  var p {.noinit.}: array[6,float64]
  p[0] = h*q*q+3*rr*e3*q
  p[1] = r*q*q+2*h*q+3*rr*(e3+e2*q)+4*r3*s*e3
  p[2] = h*(1+2*r*q)+2*r*q+3*rr*(e3*r+e2)+4*r3*e3
  p[3] = 2*r*h+r*(1+2*r*q)+3*r3*e2
  p[4] = rr*(h+2)
  p[5] = r3
  var n = extent
  var total = 0.0
  while n mod 2 == 0:
    if primed:
      let sn = sin(angle/float64(2*n))
      total = total - logRatio(p, 4, -4*sn*sn)
    let a0 = p[0]; let b1 = p[1]; let c2 = p[2]
    let d3 = p[3]; let e4 = p[4]; let f5 = p[5]
    let t3 = d3+4*(e4+4*f5)
    let t2 = c2+4*t3
    let t1 = b1+4*t2
    p[0] = a0*(a0+4*t1)
    p[1] = b1*t1-2*a0*(c2+6*d3+32*e4+160*f5)
    p[2] = c2*t2-2*b1*(d3+6*e4+32*f5)+2*a0*(e4+10*f5)
    p[3] = d3*t3-2*c2*(e4+6*f5)+2*b1*f5
    p[4] = e4*(e4+4*f5)-2*d3*f5
    p[5] = f5*f5
    var peak = 0.0
    for k in 0..<6: peak = deviceMax(peak,deviceAbs(p[k]))
    let inv = 1/peak
    for k in 0..<6: p[k] = p[k] * inv
    n = n div 2
  let half = angle/float64(2*n)
  let sine = sin(half)
  let center = 4*sine*sine
  if not primed: total = total - logRatio(p, 0, center)
  for i in 1..n div 2:
    let phase = (2*PI)*float64(i)/float64(n)
    let sn = sin(phase/2)
    let x = 4*sn*sn
    let mid = center*cos(phase)
    let split = 2*sin(2*half)*sin(phase)
    var value = p[5]
    var even, odd = 0.0
    for j in countdown(4, 0):
      let updated = (x+mid)*even+split*odd+mid*value
      odd = (x+mid)*odd+split*even+split*value
      even = updated
      value = value*x+p[j]
    even = even / value
    odd = odd / value
    total = total - deviceLog1p(2*even+even*even-odd*odd)
  total

proc axialBlock(s: Shape; axis, lines: cint; ix: Ints; old, shifted, angles: Doubles;
                rectangle: float64; output: Doubles) {.hippoGlobal.} =
  let lane = int(threadIdx.x)
  let line = int(blockIdx.x)*lanes+lane
  let row = int(blockIdx.y)
  var value = 0.0
  if line < lines and angles[row] != 0:
    var u {.noinit.}: array[3,float64]
    var k = 0
    var multiplicity = 1
    for j in 0..<4:
      if j != axis:
        let i = ix[4*line+j]
        let p = s.off[j]+i
        u[k] = if j < axis: shifted[row*int(s.stride)+p] else: old[p]
        inc k
        if j > axis and i != 0 and 2*i != s.n[j]: multiplicity = multiplicity * 2
    value = float64(multiplicity)*axial(u[0],u[1],u[2],rectangle,s.n[axis],angles[row],line == 0)
  var tmp {.hippoShared.}: array[lanes, float64]
  tmp[lane] = value
  hipSyncthreads()
  var span = lanes div 2
  while span > 0:
    if lane < span: tmp[lane] = tmp[lane] + tmp[lane+span]
    hipSyncthreads()
    span = span div 2
  if lane == 0: output[row*int(gridDim.x)+int(blockIdx.x)] = tmp[0]

proc finish(partial: Doubles; blocks, count: cint; output: Doubles) {.hippoGlobal.} =
  let row = int(blockIdx.x)*lanes+int(threadIdx.x)
  if row >= count: return
  var total, correction = 0.0
  for j in 0..<blocks:
    let term = partial[row*int(blocks)+j]-correction
    let updated = total+term
    correction = (updated-total)-term
    total = updated
  output[row] = output[row] + total

proc marks(u: array[4,float64]; gauge: float64; clover: cint;
           linear, quartic: var float64) {.hippoDeviceInline.} =
  let rate = u[0]+u[1]+u[2]+u[3]
  var x {.noinit.}: array[4,float64]
  var w {.noinit.}: array[4,float64]
  var inv {.noinit.}: array[4,float64]
  var mean, norm, marked, first, second = 0.0
  for j in 0..<4:
    x[j] = u[j]/rate
    mean = mean + x[j]*u[j]
  for j in 0..<4:
    inv[j] = 1/(1-gauge*(u[j]+mean))
    w[j] = x[j]*inv[j]
    norm = norm + w[j]
  linear = 0.0
  for j in 0..<4:
    let diag = inv[j]*(1-w[j]/norm)
    linear = linear + (u[j]+mean)*diag
    if clover != 0:
      marked = marked + u[j]*diag
      first = first + w[j]*u[j]
      second = second + w[j]*(u[j]*u[j])
  quartic = mean*marked-second+first*first/norm

proc transposeHeat(n, nt: cint; entries: int; input, output: Doubles) {.hippoGlobal.} =
  let p = int(blockIdx.x)*lanes+int(threadIdx.x)
  if p >= entries: return
  let t = p mod int(nt)
  let k = (p div int(nt)) mod int(n)
  let row = p div (int(n)*nt)
  let old = (row*nt+t)*n+k
  output[2*p] = input[2*old]
  output[2*p+1] = input[2*old+1]

proc traceLines(s: Shape; axis, lines, first: cint; indices: Ints;
                old, shifted, heat, times, factors: Doubles; nt, ops: cint;
                gauge: float64; clover: cint; partial: Doubles) {.hippoGlobal.} =
  let lane = int(threadIdx.x)
  let line = int(blockIdx.x)
  let row = int(blockIdx.y)
  let n = int(s.n[axis])
  let basis = hippoDynamicShared(float64)
  var u {.noinit.}: array[4,float64]
  var spectator = 0.0
  var multiplicity = 1
  for j in 0..<4:
    if j != axis:
      let i = indices[4*line+j]
      let p = s.off[j]+i
      u[j] = if j < axis: shifted[row*int(s.stride)+p] else: old[p]
      spectator = spectator + u[j]
      if j > axis and i != 0 and 2*i != s.n[j]: multiplicity = multiplicity * 2
  let firstMode = int(first+line == 0)
  var k = lane
  while k < n:
    if k >= firstMode:
      let off = s.off[axis]
      u[axis] = old[off+min(k,n-k)]
      var oldLinear, oldQuartic, linear, quartic: float64
      marks(u,gauge,clover,oldLinear,oldQuartic)
      u[axis] = shifted[row*int(s.stride)+off+k]
      marks(u,gauge,clover,linear,quartic)
      basis[k] = oldLinear
      basis[n+k] = linear-oldLinear
      basis[2*n+k] = oldQuartic
      basis[3*n+k] = quartic-oldQuartic
    k = k + lanes
  hipSyncthreads()
  var t = lane
  while t < nt:
    var constant, linear, quartic = 0.0
    for k in firstMode..<n:
      let h = 2*((row*n+k)*nt+t)
      constant = constant + heat[h+1]
      linear = linear + (basis[n+k]*heat[h]+basis[k]*heat[h+1])
      if clover != 0: quartic = quartic + (basis[3*n+k]*heat[h]+basis[2*n+k]*heat[h+1])
    let weight = float64(multiplicity)*exp(-2*times[t]*spectator)
    for op in 0..<ops:
      let value = 3*constant+factors[2*op]*linear+factors[2*op+1]*quartic
      partial[((row*int(ops)+op)*nt+t)*lines+line] = weight*value
    t = t + lanes

{.pop.}

type Workspace = object
  lock: Lock
  device: cint
  stream: HipStream
  buffers: array[9,pointer]
  capacity: array[9,csize_t]

var work: Workspace
initLock(work.lock)

proc registerExit(callback: proc() {.cdecl.}): cint {.importc: "atexit", header: "<stdlib.h>".}

proc releaseWorkspace() {.cdecl.} =
  withLock work.lock:
    if work.stream != nil and hipSetDevice(work.device) == hipSuccess:
      for p in work.buffers:
        if p != nil: discard hipFree(p)
      discard hipStreamDestroy(work.stream)
      work.stream = nil

proc reserve[T](slot, count: int; device: var ptr UncheckedArray[T]): cint =
  let bytes = csize_t(count)*csize_t(sizeof(T))
  if work.capacity[slot] < bytes:
    var replacement: pointer
    result = hipMalloc(addr replacement,bytes)
    if result != hipSuccess: return
    if work.buffers[slot] != nil:
      result = hipFree(work.buffers[slot])
      if result != hipSuccess:
        discard hipFree(replacement)
        return
    work.buffers[slot] = replacement
    work.capacity[slot] = bytes
  device = cast[ptr UncheckedArray[T]](work.buffers[slot])

proc upload[T](slot, count: int; host: ptr UncheckedArray[T]; device: var ptr UncheckedArray[T]): cint =
  result = reserve(slot,count,device)
  if result == hipSuccess:
    result = hipMemcpyAsync(device,host,csize_t(count)*csize_t(sizeof(T)),hipMemcpyHostToDevice,work.stream)

template check(call: untyped) =
  block:
    let status = call
    if status != hipSuccess:
      # All borrowed host pointers must be idle before control returns.
      if work.stream != nil: discard hipStreamSynchronize(work.stream)
      return status

template prepare() =
  var device: cint
  check hipGetDevice(addr device)
  if work.stream == nil:
    check hipStreamCreateWithFlags(addr work.stream,hipStreamNonBlocking)
    # Register after HIP initialization so the stream and buffers are released
    # while its allocator and context are still live, including at dlclose.
    if registerExit(releaseWorkspace) != 0:
      discard hipStreamDestroy(work.stream)
      work.stream = nil
      return hipErrorOutOfMemory
    work.device = device
  elif device != work.device:
    var invalidDevice {.importc: "hipErrorInvalidDevice", header: "<hip/hip_runtime.h>".}: cint
    return invalidDevice

proc shape(lengths: Ints): Shape =
  for j in 0..<4:
    result.n[j] = lengths[j]
    result.off[j] = result.stride
    result.stride += lengths[j]

proc blocks(size: int): uint32 {.inline.} =
  uint32((size+lanes-1) div lanes)

proc fv_compact_axis_log_gpu*(axis, rows, lines: cint; lengths, ix: Ints;
                             old, shift, angles, output: Doubles; rectangle: float64): cint
 =
  if axis < 0 or axis >= 4 or rows <= 0 or lines <= 0: return hipErrorInvalidValue
  let s = shape(lengths)
  let groups = cint(blocks(lines))
  var indices: Ints
  var du, ds, da, partial, dest: Doubles
  withLock work.lock:
    prepare()
    check upload(0,4*int(lines),ix,indices)
    check upload(1,s.stride,old,du)
    check upload(2,int(rows)*s.stride,shift,ds)
    check upload(3,rows,angles,da)
    check reserve(4,int(rows)*groups,partial)
    check upload(5,rows,output,dest)
    check hippoLaunchKernel(axialBlock,newDim3(uint32(groups),uint32(rows)),newDim3(lanes),0,
                            work.stream,hippoArgs(s,axis,lines,indices,du,ds,da,rectangle,partial))
    check hippoLaunchKernel(finish,newDim3(blocks(rows)),newDim3(lanes),0,work.stream,
                            hippoArgs(partial,groups,rows,dest))
    check hipMemcpyAsync(output,dest,csize_t(rows)*8,hipMemcpyDeviceToHost,work.stream)
    check hipStreamSynchronize(work.stream)

proc fv_compact_trace_gpu*(axis, rows, lines, first, nt, ops, clover: cint; lengths, ix: Ints;
                          old, shift, heat, times, factors, output: Doubles; gauge: float64): cint
 =
  if axis < 0 or axis >= 4 or rows <= 0 or lines <= 0 or nt <= 0 or ops <= 0:
    return hipErrorInvalidValue
  let s = shape(lengths)
  let n = s.n[axis]
  let count = rows*nt*ops
  let entries = int(rows)*nt*n
  var indices: Ints
  var du, ds, dh, orderedHeat, dt, df, partial, dest: Doubles
  withLock work.lock:
    prepare()
    check upload(0,4*int(lines),ix,indices)
    check upload(1,s.stride,old,du)
    check upload(2,int(rows)*s.stride,shift,ds)
    check upload(3,2*entries,heat,dh)
    check reserve(6,2*entries,orderedHeat)
    check hippoLaunchKernel(transposeHeat,newDim3(blocks(entries)),newDim3(lanes),0,work.stream,
                            hippoArgs(n,nt,entries,dh,orderedHeat))
    check upload(4,nt,times,dt)
    check upload(5,2*int(ops),factors,df)
    check reserve(7,int(count)*lines,partial)
    check reserve(8,count,dest)
    check hipMemsetAsync(dest,0,csize_t(count)*8,work.stream)
    check hippoLaunchKernel(traceLines,newDim3(uint32(lines),uint32(rows)),newDim3(lanes),
                            csize_t(n)*32,work.stream,hippoArgs(s,axis,lines,first,indices,du,ds,
                            orderedHeat,dt,df,nt,ops,gauge,clover,partial))
    check hippoLaunchKernel(finish,newDim3(blocks(count)),newDim3(lanes),0,work.stream,
                            hippoArgs(partial,lines,count,dest))
    check hipMemcpyAsync(output,dest,csize_t(count)*8,hipMemcpyDeviceToHost,work.stream)
    check hipStreamSynchronize(work.stream)

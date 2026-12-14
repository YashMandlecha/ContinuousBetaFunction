## Persistent HIP evaluation of the signed Wilson residual using Hippo device
## pragmas and launch argument packing (monofuel/hippo fb44097a, gfrg_hip).
## FP64 launch geometry, cyclic orientation and 128-point reduction tree follow
## A/round_05_composition/gpu_action_square/residual_{pairs,nodes}.hip.
import gfrg_hip
include residual_spatial

const lanes = 128

proc triangles(shape, modes, starts: Integers; axes: Reals; gauge, e0, e1, e2: float64;
               nobs, gg: cint; profiles: Reals; nprofile: cint; locations, terms: Integers;
               nterm, n: cint; rates, amps: Reals) {.hippoGlobal.} =
  let row = int(blockIdx.x*blockDim.x+threadIdx.x)
  if row < n.int:
    var energies {.noinit.}: array[3, float64]
    energies[0] = e0
    energies[1] = e1
    energies[2] = e2
    spatial(shape,modes,starts,axes,gauge,cast[Reals](addr energies[0]),nobs.int,gg != 0,
            profiles,nprofile.int,locations,terms,nterm.int,n.int,row,rates,amps)

proc readout(rates, amps, times, weights: Reals; n, nobs, column0, nt: cint;
             partials: Reals) {.hippoGlobal.} =
  let lane = int(threadIdx.x)
  let row = lanes*int(blockIdx.x)+lane
  let col = column0.int+int(blockIdx.y)
  let t = times[col]
  var work {.hippoShared.}: array[3, array[lanes, float64]]
  var sums {.noinit.}: array[3, float64]
  for op in 0..2: sums[op] = 0.0
  if row < n.int:
    for orient in 0..2:
      let x = rates[orient*n.int+row]
      let y = rates[((orient+1) mod 3)*n.int+row]
      let z = rates[((orient+2) mod 3)*n.int+row]
      let s = x+y
      let h = first(z,s,t)
      var f {.noinit.}: array[8, float64]
      f[0] = residualExp(-2.0*z*t)
      f[1] = residualExp(-t*(s+z))
      f[2] = first(2.0*z,z+s,t)
      f[3] = first(z+s,2.0*s,t)
      f[4] = first(s,2.0*s,t)
      f[5] = h*h
      f[6] = second(2.0*x,s+z,2.0*s,t)
      f[7] = second(2.0*x,s,2.0*s,t)
      for op in 0..<nobs.int:
        let a = ((orient*nobs.int+op)*n.int+row)*11+3
        var value = 0.0
        for j in 0..7: value = value+f[j]*amps[a+j]
        sums[op] = sums[op]+value
  for op in 0..<nobs.int:
    work[op][lane] = if row<n.int: sums[op]*weights[row]*t*t else: 0.0
  hipSyncthreads()
  var shift = lanes div 2
  while shift > 0:
    if lane < shift:
      for op in 0..<nobs.int: work[op][lane] = work[op][lane]+work[op][lane+shift]
    hipSyncthreads()
    shift = shift div 2
  if lane == 0:
    for op in 0..<nobs.int:
      partials[(op*nt.int+col)*int(gridDim.x)+int(blockIdx.x)] = work[op][0]

proc absoluteRows(amps, weights: Reals; n, nobs: cint; dest: Reals) {.hippoGlobal.} =
  let lane = int(threadIdx.x)
  let row = lanes*int(blockIdx.x)+lane
  let col = int(blockIdx.y)
  let op = col div 11
  let channel = col mod 11
  var work {.hippoShared.}: array[lanes, float64]
  var value = 0.0
  if row<n.int:
    for orient in 0..2:
      value = value+residualAbs(amps[((orient*nobs.int+op)*n.int+row)*11+channel])
    value = value*residualAbs(weights[row])
  work[lane] = value
  hipSyncthreads()
  var shift = lanes div 2
  while shift > 0:
    if lane<shift: work[lane] = work[lane]+work[lane+shift]
    hipSyncthreads()
    shift = shift div 2
  if lane == 0: dest[col*int(gridDim.x)+int(blockIdx.x)] = work[0]

type
  DeviceBuffer[T] = object
    data: ptr UncheckedArray[T]
    capacity: int
  ResidualRequest = object
    stream: HipStream
    shape, starts, terms, modes, locations: DeviceBuffer[int64]
    axes, profiles, times, weights, rates, amps, nodes, absolute: DeviceBuffer[float64]
    gauge: float64
    nterm, nprofile, nt: cint

proc calloc(count, size: csize_t): pointer {.importc, header: "<stdlib.h>".}
proc free(p: pointer) {.importc, header: "<stdlib.h>".}

proc reserve[T](buf: var DeviceBuffer[T]; count: int): cint =
  if count <= buf.capacity: return hipSuccess
  var next: pointer
  let rc = hipMalloc(addr next, csize_t(count)*csize_t(sizeof(T)))
  if rc != hipSuccess: return rc
  if buf.data != nil: discard hipFree(buf.data)
  buf.data = cast[ptr UncheckedArray[T]](next)
  buf.capacity = count
  hipSuccess

proc upload[T](buf: var DeviceBuffer[T]; src: ptr UncheckedArray[T]; count: int;
               stream: HipStream): cint =
  let rc = buf.reserve(count)
  if rc != hipSuccess or count == 0: return rc
  hipMemcpyAsync(buf.data,src,csize_t(count)*csize_t(sizeof(T)),hipMemcpyHostToDevice,stream)

template checked(req: ptr ResidualRequest; operation: untyped) =
  block:
    let status = operation
    if status != hipSuccess:
      if req.stream != nil: discard hipStreamSynchronize(req.stream)
      return status

proc fv_residual_hip_create*(outHandle: ptr pointer; shape, starts: Integers; axes: Reals;
                            gauge: float64; terms: Integers; nterm: cint; profiles: Reals;
                            nprofile, profileRows: cint; times: Reals; nt: cint): cint
 =
  if outHandle == nil: return hipErrorInvalidValue
  let r = cast[ptr ResidualRequest](calloc(1,sizeof(ResidualRequest).csize_t))
  # The Python request owns cleanup even if a later upload fails.
  outHandle[] = r
  if r == nil: return hipErrorOutOfMemory
  r.nterm = nterm
  r.nprofile = nprofile
  r.gauge = gauge
  r.nt = nt
  checked(r,hipStreamCreateWithFlags(addr r.stream,hipStreamNonBlocking))
  checked(r,r.shape.upload(shape,4,r.stream))
  checked(r,r.starts.upload(starts,4,r.stream))
  checked(r,r.axes.upload(axes,2*int(starts[3]+shape[3]),r.stream))
  checked(r,r.terms.upload(terms,6*nterm.int,r.stream))
  checked(r,r.profiles.upload(profiles,nprofile.int*profileRows.int,r.stream))
  checked(r,r.times.upload(times,nt.int,r.stream))
  hipStreamSynchronize(r.stream)

proc fv_residual_hip_run*(handle: pointer; modes, locations: Integers; weights: Reals; n: cint;
                         energies: Reals; nobs, gg: cint; localProfiles: Reals; localRows: cint;
                         nodes, absolute: Reals): cint =
  let r = cast[ptr ResidualRequest](handle)
  if r == nil or n<=0 or nobs<1 or nobs>3: return hipErrorInvalidValue
  let blocks = (n.int+lanes-1) div lanes
  let nodeCount = nobs.int*r.nt.int*blocks
  let absCount = nobs.int*11*blocks
  checked(r,r.modes.upload(modes,12*n.int,r.stream))
  checked(r,r.locations.upload(locations,4*n.int,r.stream))
  checked(r,r.weights.upload(weights,n.int,r.stream))
  checked(r,r.profiles.upload(localProfiles,localRows.int*r.nprofile.int,r.stream))
  checked(r,r.rates.reserve(3*n.int))
  checked(r,r.amps.reserve(3*nobs.int*11*n.int))
  checked(r,r.nodes.reserve(nodeCount))
  checked(r,r.absolute.reserve(absCount))

  let e0 = energies[0]
  let e1 = if nobs>1: energies[1] else: 0.0
  let e2 = if nobs>2: energies[2] else: 0.0
  checked(r,hippoLaunchKernel(triangles,newDim3(uint32((n.int+63) div 64)),newDim3(64),
    0,r.stream,hippoArgs(r.shape.data,r.modes.data,r.starts.data,r.axes.data,r.gauge,
                         e0,e1,e2,nobs,gg,r.profiles.data,r.nprofile,r.locations.data,
                         r.terms.data,r.nterm,n,r.rates.data,r.amps.data)))
  var col = 0.cint
  while col<r.nt:
    let count = min(65535.cint,r.nt-col)
    checked(r,hippoLaunchKernel(readout,newDim3(uint32(blocks),uint32(count)),newDim3(lanes),
      0,r.stream,hippoArgs(r.rates.data,r.amps.data,r.times.data,r.weights.data,n,nobs,
                           col,r.nt,r.nodes.data)))
    col += count
  checked(r,hippoLaunchKernel(absoluteRows,newDim3(uint32(blocks),uint32(nobs*11)),newDim3(lanes),
    0,r.stream,hippoArgs(r.amps.data,r.weights.data,n,nobs,r.absolute.data)))
  checked(r,hipMemcpyAsync(nodes,r.nodes.data,csize_t(nodeCount*8),hipMemcpyDeviceToHost,r.stream))
  checked(r,hipMemcpyAsync(absolute,r.absolute.data,csize_t(absCount*8),hipMemcpyDeviceToHost,r.stream))
  hipStreamSynchronize(r.stream)

proc release[T](buf: DeviceBuffer[T]) =
  if buf.data != nil: discard hipFree(buf.data)

proc fv_residual_hip_free*(handle: pointer) =
  let r = cast[ptr ResidualRequest](handle)
  if r == nil: return
  if r.stream != nil: discard hipStreamDestroy(r.stream)
  release(r.shape)
  release(r.starts)
  release(r.terms)
  release(r.modes)
  release(r.locations)
  release(r.axes)
  release(r.profiles)
  release(r.times)
  release(r.weights)
  release(r.rates)
  release(r.amps)
  release(r.nodes)
  release(r.absolute)
  free(r)

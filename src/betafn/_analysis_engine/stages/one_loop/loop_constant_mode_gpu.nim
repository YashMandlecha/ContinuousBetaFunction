## HIP evaluation of the constant-mode samples: one thread per sample, FP64.
## The arithmetic is loop_constant_mode_arithmetic, shared with the CPU loop. The cut needs a
## workspace of cmCutWork doubles per sample; samples are evaluated in chunks of at most
## cmChunk, with the workspace interleaved over the chunk (element k of lane l at k·chunk + l).
import gfrg_hip

include loop_constant_mode_arithmetic

const
  cmLanes = 64
  cmChunk = 8192

proc constantModeKernel(n, first, chunk: cint; samples: CmOut; ell, volume, c1: float64; nodes: CmOut;
                        nodeCount: cint; fixedStep, kappa: float64; always, cut: cint;
                        q0, q1, q2, q3: float64; ws: CmOut; output: CmOut) {.hippoGlobal.} =
  let lane = int(blockIdx.x*blockDim.x+threadIdx.x)
  let i = int(first)+lane
  if lane >= int(chunk) or i >= int(n): return
  var cc {.noinit.}: array[4, C3]
  for mu in 0..<4:
    for k in 0..<9:
      cc[mu].re[k] = samples[i*72+mu*18+k]
      cc[mu].im[k] = samples[i*72+mu*18+9+k]
  var quanta {.noinit.}: array[4, float64]
  quanta[0] = q0
  quanta[1] = q1
  quanta[2] = q2
  quanta[3] = q3
  let stride = cmStride+3*int(nodeCount)
  constantModeSample(cc, ell, volume, c1, nodes, int(nodeCount), fixedStep, kappa, always != 0, cut != 0,
                     quanta, cast[CmOut](addr ws[lane]), int(chunk), cast[CmOut](addr output[i*stride]))

proc constantModeCutKernel(n, first, chunk: cint; samples: CmOut; ell, c1: float64;
                           q0, q1, q2, q3: float64; ws: CmOut; output: CmOut) {.hippoGlobal.} =
  let lane = int(blockIdx.x*blockDim.x+threadIdx.x)
  let i = int(first)+lane
  if lane >= int(chunk) or i >= int(n): return
  var cc {.noinit.}: array[4, C3]
  for mu in 0..<4:
    for k in 0..<9:
      cc[mu].re[k] = samples[i*72+mu*18+k]
      cc[mu].im[k] = samples[i*72+mu*18+9+k]
  var quanta {.noinit.}: array[4, float64]
  quanta[0] = q0
  quanta[1] = q1
  quanta[2] = q2
  quanta[3] = q3
  constantModeCutSample(cc, ell, c1, quanta, cast[CmOut](addr ws[lane]), int(chunk),
                        cast[CmOut](addr output[2*i]))

proc runChunks(n: cint; samples: ptr UncheckedArray[float64]; outWidth: int; useWorkspace: bool;
               output: ptr UncheckedArray[float64];
               launch: proc (stream: HipStream; first, chunk: cint; s, o, w: CmOut): cint): cint =
  ## Copy the samples, launch the kernel per chunk, copy the output back.
  let chunk = cint(min(int(n), cmChunk))
  var stream: HipStream
  var ds, dout, dws: pointer
  result = hipStreamCreateWithFlags(addr stream, hipStreamNonBlocking)
  if result != hipSuccess: return
  template check(call: untyped) =
    block:
      let status = call
      if status != hipSuccess:
        discard hipStreamSynchronize(stream)
        if ds != nil: discard hipFree(ds)
        if dout != nil: discard hipFree(dout)
        if dws != nil: discard hipFree(dws)
        discard hipStreamDestroy(stream)
        return status
  check hipMalloc(addr ds, csize_t(n)*72*8)
  check hipMalloc(addr dout, csize_t(n)*csize_t(outWidth)*8)
  if useWorkspace: check hipMalloc(addr dws, csize_t(chunk)*csize_t(cmCutWork)*8)
  check hipMemcpyAsync(ds, samples, csize_t(n)*72*8, hipMemcpyHostToDevice, stream)
  var first = 0
  while first < int(n):
    check launch(stream, cint(first), chunk, cast[CmOut](ds), cast[CmOut](dout), cast[CmOut](dws))
    check hipGetLastError()
    first += int(chunk)
  check hipMemcpyAsync(output, dout, csize_t(n)*csize_t(outWidth)*8, hipMemcpyDeviceToHost, stream)
  check hipStreamSynchronize(stream)
  discard hipFree(ds)
  discard hipFree(dout)
  if dws != nil: discard hipFree(dws)
  discard hipStreamDestroy(stream)
  result = hipSuccess

proc fv_constant_mode_gpu*(n: cint; samples: ptr UncheckedArray[float64]; ell, volume, c1: float64;
                           nodes: ptr UncheckedArray[float64]; nodeCount: cint;
                           fixedStep, kappa: float64; always, cut: cint; quanta: array[4, float64];
                           output: ptr UncheckedArray[float64]): cint =
  ## Evaluate n samples (72 doubles each: re and im of C_0..C_3, row major) on the current
  ## device. output receives cmStride + 3·nodeCount doubles per sample. With cut != 0 the
  ## samples in the domain also get λ_K and λ_FP (quanta[μ] = 2π/N_μ).
  if n <= 0 or nodeCount <= 0: return hipErrorInvalidValue
  var dn: pointer
  result = hipMalloc(addr dn, csize_t(nodeCount)*8)
  if result != hipSuccess: return
  result = hipMemcpy(dn, nodes, csize_t(nodeCount)*8, hipMemcpyHostToDevice)
  if result != hipSuccess:
    discard hipFree(dn)
    return
  let t = cast[CmOut](dn)
  let q = quanta
  result = runChunks(n, samples, cmStride+3*int(nodeCount), cut != 0, output,
    proc (stream: HipStream; first, chunk: cint; s, o, w: CmOut): cint =
      hippoLaunchKernel(constantModeKernel, newDim3(uint32((int(chunk)+cmLanes-1) div cmLanes)),
                        newDim3(cmLanes), 0, stream,
                        hippoArgs(n, first, chunk, s, ell, volume, c1, t, nodeCount, fixedStep, kappa, always,
                                  cut, q[0], q[1], q[2], q[3], w, o)))
  discard hipFree(dn)

proc fv_constant_mode_cut_gpu*(n: cint; samples: ptr UncheckedArray[float64]; ell, c1: float64;
                               quanta: array[4, float64]; output: ptr UncheckedArray[float64]): cint =
  ## λ_K and λ_FP of n samples (root units) on the current device, two doubles per sample.
  if n <= 0: return hipErrorInvalidValue
  let q = quanta
  runChunks(n, samples, 2, true, output,
    proc (stream: HipStream; first, chunk: cint; s, o, w: CmOut): cint =
      hippoLaunchKernel(constantModeCutKernel, newDim3(uint32((int(chunk)+cmLanes-1) div cmLanes)),
                        newDim3(cmLanes), 0, stream,
                        hippoArgs(n, first, chunk, s, ell, c1, q[0], q[1], q[2], q[3], w, o)))

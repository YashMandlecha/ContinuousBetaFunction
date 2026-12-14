## Persistent FP64 evaluation of the Wilson-subtracted gauge determinant.
import std/math
import gfrg_hip, fv_matching_matrix

type
  Ints = ptr UncheckedArray[cint]
  Floats = ptr UncheckedArray[cdouble]
  MatchingPlan = object
    stream: HipStream
    directions, starts, indices: Ints
    coeff, phase, jets: Jets
    momenta, output: Floats
    shifts, capacity: cint

proc cCalloc(count, size: csize_t): pointer {.importc: "calloc", header: "<stdlib.h>".}
proc cFree(p: pointer) {.importc: "free", header: "<stdlib.h>".}

proc close(plan: ptr MatchingPlan) =
  if plan == nil: return
  if plan.stream != nil: discard hipStreamSynchronize(plan.stream)
  for slot in [cast[pointer](plan.directions), cast[pointer](plan.starts), cast[pointer](plan.indices),
               cast[pointer](plan.coeff), cast[pointer](plan.phase), cast[pointer](plan.jets),
               cast[pointer](plan.momenta), cast[pointer](plan.output)]:
    if slot != nil: discard hipFree(slot)
  if plan.stream != nil: discard hipStreamDestroy(plan.stream)
  cFree(plan)

proc fv_matching_gpu_open*(ns, nnz, capacity: cint; directions, starts, indices: Ints;
                           coeff: Jets; handle: ptr pointer): cint =
  if handle == nil: return hipErrorInvalidValue
  handle[] = nil
  if ns <= 0 or nnz <= 0 or capacity <= 0 or directions == nil or starts == nil or
      indices == nil or coeff == nil or starts[0] != 0 or starts[224] != nnz:
    return hipErrorInvalidValue
  for j in 0..<224:
    if starts[j+1] < starts[j]: return hipErrorInvalidValue
  for j in 0..<int(nnz):
    if indices[j] < 0 or indices[j] >= ns: return hipErrorInvalidValue
  let p = cast[ptr MatchingPlan](cCalloc(1, sizeof(MatchingPlan).csize_t))
  if p == nil: return hipErrorOutOfMemory
  p.shifts = ns
  p.capacity = capacity
  template check(operation: untyped) =
    block:
      let status = operation
      if status != hipSuccess:
        close(p)
        return status
  template reserve(field, count: untyped) =
    check hipMalloc(cast[ptr pointer](addr p.field), csize_t(count)*csize_t(sizeof(p.field[0])))
  template upload(field, data, count: untyped) =
    reserve(field, count)
    check hipMemcpyAsync(p.field, data, csize_t(count)*csize_t(sizeof(p.field[0])),
                         hipMemcpyHostToDevice, p.stream)
  check hipStreamCreateWithFlags(addr p.stream, hipStreamNonBlocking)
  upload(directions, directions, 4*int(ns))
  upload(starts, starts, 225)
  upload(indices, indices, nnz)
  upload(coeff, coeff, nnz)
  reserve(phase, int(ns)*int(capacity))
  reserve(jets, 224*int(capacity))
  reserve(momenta, 4*int(capacity))
  reserve(output, capacity)
  check hipStreamSynchronize(p.stream)
  handle[] = p
  return hipSuccess

proc matchingPhases(n: cint; directions: Ints; p: Floats; phase: Jets) {.hippoGlobal.} =
  let i = int(blockIdx.x*blockDim.x+threadIdx.x)
  let shift = int(blockIdx.y)
  if i < n:
    var angle = 0.0
    for a in 0..<4:
      angle = angle + p[4*i+a]*float64(directions[4*shift+a])
    phase[shift*int(n)+i] = JetValue(re: cos(angle), im: sin(angle))

proc matchingJets(n: cint; starts, indices: Ints; coeff, phase, jets: Jets) {.hippoGlobal.} =
  let i = int(blockIdx.x*blockDim.x+threadIdx.x)
  let j = int(blockIdx.y)
  if i < n:
    var z = JetValue(re: 0, im: 0)
    for k in starts[j]..<starts[j+1]:
      z = addJet(z, mulJet(coeff[k],phase[int(indices[k])*int(n)+i]))
    jets[j*int(n)+i] = z

proc matchingTrace(n: cint; c1: float64; p: Floats; jets: Jets; output: Floats) {.hippoGlobal.} =
  let i = int(blockIdx.x*blockDim.x+threadIdx.x)
  if i < n:
    output[i] = traceDifference(cast[Floats](addr p[4*i]), c1, cast[Jets](addr jets[i]), int(n))

proc fv_matching_gpu_run*(handle: pointer; n: cint; c1: float64;
                          momentum, output: Floats): cint =
  let p = cast[ptr MatchingPlan](handle)
  if p == nil or n <= 0 or n > p.capacity or momentum == nil or output == nil:
    return hipErrorInvalidValue
  template check(operation: untyped) =
    block:
      let status = operation
      if status != hipSuccess:
        discard hipStreamSynchronize(p.stream)
        return status
  let bytes = csize_t(n)*csize_t(sizeof(float64))
  check hipMemcpyAsync(p.momenta, momentum, 4*bytes, hipMemcpyHostToDevice, p.stream)
  let blocks = (uint32(n)+63) div 64
  let threads = newDim3(64)
  check hippoLaunchKernel(matchingPhases, newDim3(blocks, uint32(p.shifts)), threads, 0, p.stream,
                          hippoArgs(n,p.directions,p.momenta,p.phase))
  check hippoLaunchKernel(matchingJets, newDim3(blocks,224), threads, 0, p.stream,
                          hippoArgs(n,p.starts,p.indices,p.coeff,p.phase,p.jets))
  check hippoLaunchKernel(matchingTrace, newDim3(blocks), threads, 0, p.stream,
                          hippoArgs(n,c1,p.momenta,p.jets,p.output))
  check hipMemcpyAsync(output, p.output, bytes, hipMemcpyDeviceToHost, p.stream)
  return hipStreamSynchronize(p.stream)

proc fv_matching_gpu_close*(handle: pointer) =
  close(cast[ptr MatchingPlan](handle))

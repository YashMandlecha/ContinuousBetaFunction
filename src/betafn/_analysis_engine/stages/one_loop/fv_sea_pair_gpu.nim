## Batched two-route HISQ polarization. One thread computes one FP64 tensor.
import gfrg_hip, fv_sea_paths

type
  Doubles = ptr UncheckedArray[float64]
  PairWork = object
    stream: HipStream
    momenta, loops, weights, tensors: Doubles
    capacity: cint

include fv_sea_pair_arithmetic

proc routedPairs(n: cint, momenta, loops, weights: Doubles,
                 step0, step1, step2, step3, mass2, eps: float64,
                 tensors: Doubles) {.hippoGlobal.} =
  let row = int(blockIdx.x*blockDim.x+threadIdx.x)
  if row < n.int:
    routedSeaPair(row, momenta, loops, weights, [step0, step1, step2, step3], mass2, eps, tensors)

proc pairCalloc(count, size: csize_t): pointer {.importc: "calloc", header: "<stdlib.h>".}
proc pairFree(address: pointer) {.importc: "free", header: "<stdlib.h>".}

proc fv_sea_pair_gpu_close*(handle: pointer) =
  let work = cast[ptr PairWork](handle)
  if work == nil:
    return
  if work.stream != nil:
    discard hipStreamSynchronize(work.stream)
  discard hipFree(work.momenta)
  discard hipFree(work.loops)
  discard hipFree(work.weights)
  discard hipFree(work.tensors)
  if work.stream != nil:
    discard hipStreamDestroy(work.stream)
  pairFree(work)

proc fv_sea_pair_gpu_open*(capacity: cint, handle: ptr pointer): cint =
  if handle == nil:
    return hipErrorInvalidValue
  handle[] = nil
  if capacity <= 0:
    return hipErrorInvalidValue
  let work = cast[ptr PairWork](pairCalloc(1, csize_t(sizeof(PairWork))))
  if work == nil:
    return hipErrorOutOfMemory
  work.capacity = capacity
  template checkOpen(call: untyped) =
    let status = call
    if status != hipSuccess:
      fv_sea_pair_gpu_close(work)
      return status
  template allocate(field: untyped, elements: int) =
    checkOpen(hipMalloc(cast[ptr pointer](addr field), csize_t(capacity)*csize_t(elements*sizeof(float64))))
  checkOpen(hipStreamCreateWithFlags(addr work.stream, hipStreamNonBlocking))
  allocate(work.momenta, 4)
  allocate(work.loops, 4)
  allocate(work.weights, 2)
  allocate(work.tensors, 16)
  handle[] = work
  result = hipSuccess

proc fv_sea_pair_gpu_run*(handle: pointer, n: cint, momenta, loops, weights, steps: Doubles,
                          mass2, eps: float64, tensors: Doubles): cint =
  let work = cast[ptr PairWork](handle)
  if work == nil or n <= 0 or n > work.capacity or momenta == nil or loops == nil or
      weights == nil or steps == nil or tensors == nil:
    return hipErrorInvalidValue
  template checked(call: untyped) =
    let status = call
    if status != hipSuccess:
      discard hipStreamSynchronize(work.stream)
      return status
  let bytes = csize_t(n)*csize_t(sizeof(float64))
  checked(hipMemcpyAsync(work.momenta, momenta, 4*bytes, hipMemcpyHostToDevice, work.stream))
  checked(hipMemcpyAsync(work.loops, loops, 4*bytes, hipMemcpyHostToDevice, work.stream))
  checked(hipMemcpyAsync(work.weights, weights, 2*bytes, hipMemcpyHostToDevice, work.stream))
  checked(hippoLaunchKernel(routedPairs, newDim3((uint32(n)+63) div 64), newDim3(64),
    0, work.stream, hippoArgs(n, work.momenta, work.loops, work.weights, steps[0], steps[1],
                             steps[2], steps[3], mass2, eps, work.tensors)))
  checked(hipMemcpyAsync(tensors, work.tensors, 16*bytes, hipMemcpyDeviceToHost, work.stream))
  result = hipStreamSynchronize(work.stream)

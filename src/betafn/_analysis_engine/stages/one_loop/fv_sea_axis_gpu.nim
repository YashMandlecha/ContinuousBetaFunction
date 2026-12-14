## Batched in-place complex FFT of one marked HISQ position axis. The
## caller supplies the reflections and phase factors for the half-link DCT.
import std/complex
import gfrg_hip, loop_request

const
  fftHeader = "<hipfft/hipfft.h>"
  maxAxisBytes = 8*1024*1024
  maxBatchValues = 65536

type
  FftPlan {.importcpp: "hipfftHandle", header: fftHeader.} = pointer
  FftComplex {.importcpp: "hipfftDoubleComplex", header: fftHeader.} = object
  FftType {.importcpp: "hipfftType", header: fftHeader.} = distinct cint
  SeaAxisDevice* = object
    capacity*: int
    stream: HipStream
    plan: FftPlan
    scratch, values: pointer

var z2z {.importcpp: "HIPFFT_Z2Z", header: fftHeader.}: FftType
proc fftCreate(plan: ptr FftPlan): cint {.importcpp: "hipfftCreate(@)", header: fftHeader.}
proc fftAuto(plan: FftPlan; enabled: cint): cint
  {.importcpp: "hipfftSetAutoAllocation(@)", header: fftHeader.}
proc fftSize(plan: FftPlan; cells: cint; kind: FftType; batch: cint; work: ptr csize_t): cint
  {.importcpp: "hipfftMakePlan1d(@)", header: fftHeader.}
proc fftWork(plan: FftPlan; work: pointer): cint
  {.importcpp: "hipfftSetWorkArea(@)", header: fftHeader.}
proc fftStream(plan: FftPlan; stream: HipStream): cint
  {.importcpp: "hipfftSetStream(@)", header: fftHeader.}
proc fftExecute(plan: FftPlan; source, dest: ptr FftComplex; direction: cint): cint
  {.importcpp: "hipfftExecZ2Z(@)", header: fftHeader.}
proc fftDestroy(plan: FftPlan): cint {.importcpp: "hipfftDestroy(@)", header: fftHeader.}

proc closeSeaAxis*(axis: var SeaAxisDevice) =
  if axis.stream != nil: discard hipStreamSynchronize(axis.stream)
  if axis.plan != nil: discard fftDestroy(axis.plan)
  if axis.scratch != nil: discard hipFree(axis.scratch)
  if axis.values != nil: discard hipFree(axis.values)
  if axis.stream != nil: discard hipStreamDestroy(axis.stream)
  axis = default(SeaAxisDevice)

proc prepareSeaAxis*(period, lines: int): SeaAxisDevice =
  ## Disable implicit FFT workspace allocation and admit only the bounded
  ## tile plus its reported work area. Leave the CPU path available on
  ## unsupported geometry or allocation pressure.
  if period <= 1 or period > maxBatchValues div 2: return
  var axis: SeaAxisDevice
  var ready = false
  defer:
    if not ready: closeSeaAxis(axis)
  template check(call: untyped) =
    if call != 0: return
  axis.capacity = min(lines, maxBatchValues div period)
  let bytes = axis.capacity*period*sizeof(Complex64)
  var workspace: csize_t
  check fftCreate(addr axis.plan)
  check fftAuto(axis.plan, 0)
  check fftSize(axis.plan, period.cint, z2z, axis.capacity.cint, addr workspace)
  if workspace > csize_t(maxAxisBytes-bytes): return
  check hipStreamCreateWithFlags(addr axis.stream, hipStreamNonBlocking)
  if workspace > 0:
    check hipMalloc(addr axis.scratch, workspace)
    check fftWork(axis.plan, axis.scratch)
  check hipMalloc(addr axis.values, csize_t(bytes))
  check fftStream(axis.plan, axis.stream)
  ready = true
  axis

proc transformSeaAxis*(axis: SeaAxisDevice; values: var openArray[Complex64]) =
  let data = cast[ptr FftComplex](axis.values)
  let host = addr values[0]
  let bytes = csize_t(values.len*sizeof(Complex64))
  template check(call: untyped) =
    let status = call
    if status != 0:
      discard hipStreamSynchronize(axis.stream)
      raise newException(LoopNumericalError, "HIP folded sea axis transform failed with status " & $status)
  check hipMemcpyAsync(data, host, bytes, hipMemcpyHostToDevice, axis.stream)
  check fftExecute(axis.plan, data, data, 1)
  check hipMemcpyAsync(host, data, bytes, hipMemcpyDeviceToHost, axis.stream)
  check hipStreamSynchronize(axis.stream)

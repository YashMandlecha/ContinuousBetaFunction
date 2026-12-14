## Bounded device readout for relative HISQ winding logarithms. Axis heat
## changes and pair products are shared by the independent sheet threads.
import std/math
import fv_hisq, fv_sea_gpu_common, gfrg_hip, loop_request

type
  F = SeaView[float64]
  I = SeaView[int64]
  WindTile {.bycopy.} = object
    points, axisLabels, sheets, pairCount: cint

include fv_hisq_winding_arithmetic

proc buildWindAxes(rule: WindRule; tile: WindTile; theta, soft, changes, harmonic: F)
    {.hippoGlobal.} =
  let i = int(blockIdx.x*blockDim.x+threadIdx.x)
  let axes = 4*int(tile.axisLabels)
  if i < int(tile.points)*axes:
    var data {.noinit.} = rule
    let row = i div axes
    windingAxis(addr data, tile.axisLabels.int, i mod axes, theta[i],
      viewAt(soft, row*axes*int(rule.ns)), viewAt(changes, row*2*axes*int(rule.nt)),
      viewAt(harmonic, i*int(rule.nw)))

proc buildWindPairs(rule: WindRule; tile: WindTile; changes, pairs, linear: F) {.hippoGlobal.} =
  let i = int(blockIdx.x*blockDim.x+threadIdx.x)
  let pairCount = int(tile.pairCount)
  if i < int(tile.points)*pairCount:
    var data {.noinit.} = rule
    let row = i div pairCount
    windingPair(addr data, tile.axisLabels.int, i mod pairCount,
      viewAt(changes, row*8*int(tile.axisLabels)*int(rule.nt)),
      viewAt(pairs, row*2*pairCount*int(rule.nt)), viewAt(linear, row*pairCount))

proc readWindSheets(rule: WindRule; tile: WindTile; theta: F; sheets: I;
                    soft, changes, pairs, linear, output: F) {.hippoGlobal.} =
  let i = int(blockIdx.x*blockDim.x+threadIdx.x)
  let sheetCount = int(tile.sheets)
  if i < int(tile.points)*sheetCount:
    var data {.noinit.} = rule
    let row = i div sheetCount
    let axes = 4*int(tile.axisLabels)
    let pairCount = int(tile.pairCount)
    let pairData = if pairCount == 0: nil else: viewAt(pairs, row*2*pairCount*int(rule.nt))
    let linearData = if pairCount == 0: nil else: viewAt(linear, row*pairCount)
    output[i] = windingSheet(addr data, tile.axisLabels.int, i mod sheetCount, pairCount > 0,
      viewAt(theta, row*axes), sheets, viewAt(soft, row*axes*int(rule.ns)),
      viewAt(changes, row*2*axes*int(rule.nt)), pairData, linearData)

proc windingLogsGpu*(rule: WindRule; points, axisLabels, sheetCount: int;
                     theta: F; sheets: I; output: F): bool =
  ## The single allocation includes immutable request data and every scratch
  ## column. Release it before returning so compact refinement can share the
  ## device with other stages. Small requests or oversize rules use the CPU.
  if points < 32 or points*sheetCount*int(rule.nt) < 65536: return false
  const capacity = 8*1024*1024 div sizeof(float64)
  let nt = int(rule.nt)
  let ns = int(rule.ns)
  let nw = int(rule.nw)
  let degree = int(rule.degree)
  let pairCount = if sheetCount >= 8: 2*axisLabels*axisLabels else: 0
  let axes = 4*axisLabels
  let immutable = 8+4*ns+4*nt+2*nt+4*nt*nw+4*ns+8*nt+4*nt*ns+degree+4*sheetCount
  let perRow = axes+axes*ns+2*axes*nt+axes*nw+2*pairCount*nt+pairCount+sheetCount
  let batch = min(points, (capacity-immutable) div perRow)
  if batch < 16: return false
  var storage: F
  var stream: HipStream
  defer:
    if stream != nil: discard hipStreamSynchronize(stream)
    if storage != nil: discard hipFree(storage)
    if stream != nil: discard hipStreamDestroy(stream)
  template check(call: untyped) =
    let status = call
    if status == hipErrorOutOfMemory: return false
    if status != hipSuccess:
      raise newException(LoopNumericalError, "HIP HISQ winding readout failed with status " & $status)
  check(hipStreamCreateWithFlags(addr stream, hipStreamNonBlocking))
  check(seaAlloc(storage, immutable+batch*perRow))
  var offset = 0
  template reserve(count: int): F =
    block:
      let start = offset
      offset += count
      viewAt(storage, start)
  template copyInput(destination, source: untyped; count: int) =
    if count > 0:
      destination = cast[typeof(destination)](reserve(count))
      check(seaUpload(destination, source, count, stream))
  var
    device = rule
    labels: I
  copyInput(device.extent, rule.extent, 4)
  copyInput(device.softCount, rule.softCount, 4)
  copyInput(device.softIndex, rule.softIndex, 4*ns)
  copyInput(device.count, rule.count, 4*nt)
  copyInput(device.time, rule.time, nt)
  copyInput(device.weight, rule.weight, nt)
  copyInput(device.winding, rule.winding, 4*nt*nw)
  copyInput(device.refSoft, rule.refSoft, 4*ns)
  copyInput(device.hardHeat, rule.hardHeat, 4*nt)
  copyInput(device.softHeat, rule.softHeat, 4*nt)
  copyInput(device.refExp, rule.refExp, 4*nt*ns)
  copyInput(device.series, rule.series, degree)
  copyInput(labels, sheets, 4*sheetCount)
  let phase = reserve(batch*axes)
  let soft = reserve(batch*axes*ns)
  let changes = reserve(batch*2*axes*nt)
  let harmonic = reserve(batch*axes*nw)
  let pairs = reserve(batch*2*pairCount*nt)
  let linear = reserve(batch*pairCount)
  let values = reserve(batch*sheetCount)
  template grid(count: int): untyped = newDim3(uint32((count+63) div 64))
  for first in countup(0, points-1, batch):
    let count = min(batch, points-first)
    var tile = WindTile(points: cint(count), axisLabels: cint(axisLabels),
                       sheets: cint(sheetCount), pairCount: cint(pairCount))
    check(seaUpload(phase, viewAt(theta, first*axes), count*axes, stream))
    check(hippoLaunchKernel(buildWindAxes, grid(count*axes), newDim3(64), 0, stream,
      hippoArgs(device, tile, phase, soft, changes, harmonic)))
    if pairCount > 0:
      check(hippoLaunchKernel(buildWindPairs, grid(count*pairCount), newDim3(64), 0, stream,
        hippoArgs(device, tile, changes, pairs, linear)))
    check(hippoLaunchKernel(readWindSheets, grid(count*sheetCount), newDim3(64), 0, stream,
      hippoArgs(device, tile, phase, labels, soft, changes, pairs, linear, values)))
    check(hipMemcpyAsync(viewAt(output, first*sheetCount), values,
                         csize_t(count*sheetCount*sizeof(float64)), hipMemcpyDeviceToHost, stream))
    check(hipStreamSynchronize(stream))
  true

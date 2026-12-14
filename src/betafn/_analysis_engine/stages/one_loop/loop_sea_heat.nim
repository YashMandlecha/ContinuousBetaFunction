## Deterministic HISQ sea readout with the absolute Taylor rate-bin bound
## used by legacy/_sea_spectrum.py. Raw amplitudes already include -4/V.
import std/math
import fv_tree_local, loop_request
when defined(gfrgHip):
  import fv_heat_products_gpu, gfrg_hip

type Reals = ptr UncheckedArray[float64]

proc directSea(rates, amplitudes, times: Reals; modes, channels, ages: int;
               useGpu: bool; values: Reals) =
  # Avoid retaining transposed amplitudes for the full physical lattice,
  # and limit both the HIP feature upload and shared reduction workspace.
  const modesPerBatch = 65536
  const timesPerBatch = 128
  template buf(a: untyped): Reals = cast[Reals](unsafeAddr a[0])
  for first in countup(0, modes-1, modesPerBatch):
    let count = min(modesPerBatch, modes-first)
    var features = newSeq[float64](count*channels)
    for row in 0..<count:
      for ch in 0..<channels: features[row*channels+ch] = amplitudes[ch*modes+first+row]
    var halfRate, measure: seq[float64]
    let gpu = useGpu and count >= ((1 shl 17) + ages-1) div ages
    when defined(gfrgHip):
      if gpu:
        halfRate = newSeq[float64](count)
        measure = newSeq[float64](count)
        for row in 0..<count:
          halfRate[row] = rates[first+row]*0.5
          measure[row] = 1.0
    for ageStart in countup(0, ages-1, timesPerBatch):
      let ageCount = min(timesPerBatch, ages-ageStart)
      var tile = newSeq[float64](ageCount*channels)
      let selectedTimes = cast[Reals](addr times[ageStart])
      var onGpu = false
      when defined(gfrgHip):
        if gpu:
          let status = fv_heat_products_hip(count.cint, ageCount.cint, channels.cint, 0,
            buf(halfRate), buf(measure), selectedTimes, buf(features), nil, buf(tile), nil)
          if status != hipSuccess and status != hipErrorOutOfMemory:
            raise newException(LoopNumericalError, "HIP sea heat readout failed with status " & $status)
          onGpu = status == hipSuccess
      if not onGpu:
        fv_tree_readout(count.cint, ageCount.cint, channels.cint,
                        cast[Reals](addr rates[first]), buf(features), selectedTimes, buf(tile))
      for j in 0..<ageCount:
        let index = ageStart+j
        for ch in 0..<channels:
          values[ch*ages+index] += times[index]^2*tile[j*channels+ch]

proc seaRateHeat*(rates, amplitudes, times: Reals; modes, channels, ages: int;
                  atol: float64; gpu: bool; values, bounds: Reals) =
  for i in 0..<ages*channels:
    values[i] = 0
    bounds[i] = 0
  if modes == 0: return
  var largest, maxRate: float64
  for i in 0..<ages: largest = max(largest, times[i])
  for i in 0..<modes: maxRate = max(maxRate, rates[i])
  if atol < 0 or ages < 12 or maxRate*largest > 2048 or largest <= 0 or largest < 1e-308:
    directSea(rates, amplitudes, times, modes, channels, ages, gpu, values)
    return

  const degree = 8
  const inverseFactorial = [1.0, 1.0, 1.0/2, 1.0/6, 1.0/24, 1.0/120,
                            1.0/720, 1.0/5040, 1.0/40320, 1.0/362880]
  let width = 0.625/largest
  let bins = int(floor(maxRate/width))+1
  var radius = newSeq[float64](bins)
  var keys = newSeq[int](modes)
  var offsets = newSeq[float64](modes)
  var absolute = newSeq[float64](channels*bins)
  for i in 0..<modes:
    let key = int(floor(rates[i]/width))
    let offset = rates[i]-(float64(key)+0.5)*width
    keys[i] = key
    offsets[i] = largest*offset
    radius[key] = max(radius[key], abs(offset))
    for ch in 0..<channels: absolute[ch*bins+key] += abs(amplitudes[ch*modes+i])
  for i in 0..<ages:
    let t = times[i]
    for b in 0..<bins:
      let eta = radius[b]*t
      let lowRate = (float64(b)+0.5)*width-radius[b]
      let bound = exp(-t*lowRate)*eta^(degree+1)*inverseFactorial[degree+1]
      for ch in 0..<channels: bounds[ch*ages+i] += absolute[ch*bins+b]*bound
    for ch in 0..<channels:
      bounds[ch*ages+i] *= t*t
      if bounds[ch*ages+i] > atol:
        for j in 0..<ages*channels: bounds[j] = 0
        directSea(rates, amplitudes, times, modes, channels, ages, gpu, values)
        return

  var moments = newSeq[float64](bins*channels*(degree+1))
  for i in 0..<modes:
    let key = keys[i]
    var power = 1.0
    for d in 0..degree:
      for ch in 0..<channels:
        moments[(d*channels+ch)*bins+key] += amplitudes[ch*modes+i]*power
      power *= offsets[i]
  for i in 0..<ages:
    let t = times[i]
    for b in 0..<bins:
      let heat = exp(-t*(float64(b)+0.5)*width)
      for ch in 0..<channels:
        var polynomial: float64
        for d in countdown(degree, 0):
          polynomial = polynomial*(-t/largest)+moments[(d*channels+ch)*bins+b]*inverseFactorial[d]
        values[ch*ages+i] += heat*polynomial
    for ch in 0..<channels: values[ch*ages+i] *= t*t

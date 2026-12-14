## Request-level, bounded Wilson ordinary HISQ sampler. Its two routed
## Hessians, exact finite-difference Ward controls, and balance densities
## follow legacy/_sea_sample.py and analytical_reductions/05_ordinary_sea.md.
import std/math
import loop_request, loop_sea_inputs

when defined(gfrgHip):
  import fv_sea_pair_gpu, gfrg_hip

type Doubles = ptr UncheckedArray[float64]
include fv_sea_pair_arithmetic

const
  HeatComponents = 7
  BatchCapacity = 16384
  GpuMinimumPairs = 1024

type
  HeatRates = array[HeatComponents, float64]
  Mode = array[4, int64]
  Point = array[11, float64]
  LoopAxes = array[4, array[3, AxisHeat]]
  AxisHeat = object
    minimum: float64
    norms: HeatRates
    cdf: seq[float64]
  SeaSampler* = object
    extents: array[4, int]
    step: SeaTwist
    species: seq[NativeSeaSpecies]
    sheets: seq[int]
    sheetCdf: seq[float64]
    external: array[4, AxisHeat]
    externalRates: seq[float64]
    externalNorm: HeatRates
    loopHeat: seq[LoopAxes]
    loopRates: HeatRates
    device: pointer

proc prepareAxis(values, rates: openArray[float64]; minimum: float64): AxisHeat =
  let width = values.len
  result.minimum = minimum
  result.cdf = newSeq[float64](width*rates.len)
  for component, rate in rates:
    var sum = 0.0
    for j, value in values:
      sum += exp(-rate*(value-minimum))
      result.cdf[component*width+j] = sum
    result.norms[component] = sum/float64(width)
    for j in 0..<width: result.cdf[component*width+j] /= sum

proc geometricRate(first, last: float64; j: int): float64 =
  if j == 0: return first
  if j == 5: return last
  exp(ln(first)+float64(j)*(ln(last)-ln(first))/5)

proc initSeaSampler*(extents: array[4, int]; species: sink seq[NativeSeaSpecies];
                     weights: array[81, float64]; ageMin, ageMax: float64): SeaSampler =
  result.extents = extents
  result.species = species
  var total = 0.0
  for sheet, weight in weights:
    if weight <= 0: continue
    total += weight
    result.sheets.add sheet
    result.sheetCdf.add min(total, 1.0)
  if result.sheets.len == 0:
    raise newException(LoopNumericalError, "HISQ insertion has no gapped positive-weight sheets")
  result.sheetCdf[^1] = 1.0
  result.externalRates.add 0.0
  for j in 0..5:
    let r = 2*geometricRate(ageMin, ageMax, j)
    if r > result.externalRates[^1]: result.externalRates.add r
    result.loopRates[j+1] = geometricRate(0.5, (float64(max(extents))/(2*PI))^2, j)
  for j in 0..<result.externalRates.len: result.externalNorm[j] = 1.0
  for a, extent in extents:
    let step = 2*PI/float64(extent)
    result.step[a] = step
    var values = newSeq[float64](extent)
    for i in 0..<extent:
      let h = 2*sin((step/2)*float64(i))
      values[i] = h*h
    result.external[a] = prepareAxis(values, result.externalRates, 0.0)
    for j in 0..<result.externalRates.len:
      result.externalNorm[j] *= result.external[a].norms[j]
  result.loopHeat = newSeq[LoopAxes](result.species.len)
  for s, spec in result.species:
    let z = (1+spec.epsilon)/6
    for a, extent in extents:
      for choice, phase in [0.0, 1.0/3, -1.0/3]:
        let twist = centeredSeaTwist(spec.twist[a]+phase)
        var values = newSeq[float64](extent div 2)
        for i in 0..<values.len:
          let f = seaDispersion((float64(i)+twist)*result.step[a], z)
          values[i] = f*f
        result.loopHeat[s][a][choice] = prepareAxis(values, result.loopRates, min(values))

func draw(cdf: openArray[float64]; x: float64): int =
  var lo, hi: int
  hi = cdf.len
  while lo < hi:
    let mid = (lo+hi) div 2
    if cdf[mid] <= x: lo = mid+1
    else: hi = mid
  lo

func heatDensity(rates, norms: openArray[float64]; squared: float64): float64 =
  for i, rate in rates: result += exp(-rate*squared)/norms[i]
  result /= float64(rates.len)

proc drawExternal(sampler: SeaSampler; points: openArray[Point];
                  indices: ptr UncheckedArray[Mode];
                  halfMomenta: ptr UncheckedArray[SeaTwist];
                  rates: Doubles): tuple[active: seq[int], momenta: seq[SeaTwist], weight: seq[float64]] =
  for j, point in points:
    let component = int(point[0]*float64(sampler.externalRates.len))
    var mode: Mode
    var p, h: SeaTwist
    var norm, positiveNorm: float64
    for axis, extent in sampler.extents:
      let first = component*extent
      let index = draw(sampler.external[axis].cdf.toOpenArray(first, first+extent-1), point[axis+1])
      mode[axis] = int64(wrapSeaIndex(index+extent div 2, extent)-extent div 2)
      p[axis] = float64(mode[axis])*sampler.step[axis]
      h[axis] = 2*sin(p[axis]/2)
      let densityH = 2*sin(PI*float64(mode[axis])/float64(extent))
      norm += h[axis]*h[axis]
      positiveNorm += densityH*densityH
    if norm == 0: continue
    let target = result.active.len
    indices[target] = mode
    halfMomenta[target] = h
    rates[target] = norm
    result.active.add j
    result.momenta.add p
    result.weight.add 1/heatDensity(sampler.externalRates, sampler.externalNorm, positiveNorm)

proc drawLoop(sampler: SeaSampler; species, sheet: int; point: Point;
              momentum: SeaTwist): tuple[k: SeaTwist, weights: array[2, float64]] =
  let spec = sampler.species[species]
  let component = int(float64(HeatComponents)*point[5])
  let z = (1+spec.epsilon)/6
  let twist = seaSheetTwist(spec, sheet)
  var label = sheet
  var phase: array[4, int]
  for axis in countdown(3, 0):
    phase[axis] = label mod 3
    label = label div 3
  var norm: HeatRates
  for i in 0..<HeatComponents: norm[i] = 1.0
  var minimum: float64
  var squared: array[3, float64]
  for axis, n in sampler.extents:
    let extent = n div 2
    let first = component*extent
    let heat = addr sampler.loopHeat[species][axis][phase[axis]]
    let selected = draw(heat.cdf.toOpenArray(first, first+extent-1), point[axis+6])
    let k = (float64(selected)+twist[axis])*sampler.step[axis]
    result.k[axis] = k
    minimum += heat.minimum
    for i in 0..<HeatComponents: norm[i] *= heat.norms[i]
    for route, angle in [k, k+momentum[axis], k-momentum[axis]]:
      let f = seaDispersion(angle, z)
      squared[route] += f*f
  let rho = heatDensity(sampler.loopRates, norm, squared[0]-minimum)
  for route in 0..1:
    result.weights[route] = float64(spec.power)/(rho+heatDensity(sampler.loopRates, norm,
                                                                squared[route+1]-minimum))

proc closeSeaSampler*(sampler: var SeaSampler) =
  when defined(gfrgHip):
    if sampler.device != nil:
      fv_sea_pair_gpu_close(sampler.device)
      sampler.device = nil

proc seaInsertion*(sampler: var SeaSampler; points: openArray[Point]; useGpu: bool;
                   indices: ptr UncheckedArray[Mode]; half: ptr UncheckedArray[SeaTwist];
                   rates, insertion: Doubles): int =
  ## The ABI owns output arrays; the caller reads their first returned rows.
  ## Apart from those arrays, keep only one batch and one species live.
  template buffer(a: untyped): Doubles = cast[Doubles](unsafeAddr a[0])
  var start = 0
  while start < points.len:
    let stop = min(start+BatchCapacity, points.len)
    let selected = drawExternal(sampler, points.toOpenArray(start, stop-1),
                                  cast[ptr UncheckedArray[Mode]](addr indices[result]),
                                  cast[ptr UncheckedArray[SeaTwist]](addr half[result]),
                                  cast[Doubles](addr rates[result]))
    let count = selected.active.len
    if count == 0:
      start = stop
      continue
    var sheets = newSeq[int](count)
    var loops = newSeq[SeaTwist](count)
    var balance = newSeq[array[2, float64]](count)
    var pair = newSeq[array[16, float64]](count)
    for j, i in selected.active: sheets[j] = sampler.sheets[draw(sampler.sheetCdf, points[start+i][10])]
    for s, spec in sampler.species:
      for row, source in selected.active:
        (loops[row], balance[row]) = drawLoop(sampler, s, sheets[row], points[start+source], selected.momenta[row])
      var onGpu = false
      when defined(gfrgHip):
        if useGpu and count >= GpuMinimumPairs:
          if sampler.device == nil:
            let status = fv_sea_pair_gpu_open(BatchCapacity.cint, addr sampler.device)
            if status != hipSuccess and status != hipErrorOutOfMemory:
              raise newException(LoopNumericalError, "HIP sea pair workspace failed with status " & $status)
          if sampler.device != nil:
            let status = fv_sea_pair_gpu_run(sampler.device, count.cint, buffer(selected.momenta),
              buffer(loops), buffer(balance), buffer(sampler.step), spec.mass^2, spec.epsilon, buffer(pair))
            if status != hipSuccess:
              raise newException(LoopNumericalError, "HIP sea insertion failed with status " & $status)
            onGpu = true
      if not onGpu:
        for row in 0..<count:
          routedSeaPair(row, buffer(selected.momenta), buffer(loops), buffer(balance), sampler.step,
                        spec.mass^2, spec.epsilon, buffer(pair))
      for i, tensor in pair:
        for j, value in tensor: insertion[16*(result+i)+j] += value
    for i, weight in selected.weight:
      for j in 0..<16: insertion[16*(result+i)+j] *= weight
    result += count
    start = stop

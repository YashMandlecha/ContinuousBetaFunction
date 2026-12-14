## Complete ordinary coefficient, with deterministic local and action-square
## sums and the matched cubic path for the requested geometry and flow.
import std/math
import action_square, loop_ordinary_fft, loop_ordinary_gg, loop_ordinary_grid, loop_ordinary_local
import loop_ordinary_request, loop_ordinary_spectral, loop_ordinary_vertices, loop_request
import loop_sea_generic, loop_sea_inputs, loop_profile

when defined(gfrgHip):
  import action_square_gpu, gfrg_hip

type
  DeterministicSeaRows* = object
    coefficient*, timeBound*: seq[float64]
  DeterministicPart = object
    local, localBound, square, squareBound: seq[float64]

func rectangle(op: EnergyOperator): float64 =
  if op == energySymanzik: -1.0/12 else: 0.0

proc usesBoundedOrdinary*(request: LoopRequest): bool =
  request.flowC1 == 0 and request.gaugeC1 == -1.0/12 and prod(request.extents) >= 131072

proc rawSea(request: LoopRequest; species: openArray[NativeSeaSpecies]; weights: array[81,float64]):
    seq[DeterministicSeaRows] =
  if species.len == 0: return
  for coefficient in evaluateDeterministicSea(request,species,weights):
    result.add DeterministicSeaRows(coefficient:coefficient,timeBound:newSeq[float64](request.times.len))

func seaAllowsOrbits(species: openArray[NativeSeaSpecies]): bool =
  for spec in species:
    for phase in spec.twist:
      if centeredSeaTwist(2*phase) != 0: return false
  true

proc nativeLocal(request: LoopRequest; bound: float64): DeterministicPart =
  let nt = request.times.len
  let no = request.observables.len
  var energy: seq[LocalEnergy]
  for op in request.observables: energy.add (rectangle(op),op == energyClover)
  var values = newSeq[float64](nt*no*7)
  var bounds = newSeq[float64](values.len)
  localOrdinary(request.extents,request.times,request.gaugeC1,energy,
    (if bound > 0: 1e-12 else: 0.0),request.useGpu,ptrData(values),ptrData(bounds))
  result.local.setLen(nt*no)
  result.localBound.setLen(nt*no)
  template collect() =
    for i in 0..<no:
      for t in 0..<nt:
        let dest = i*nt+t
        result.local[dest] = 0
        result.localBound[dest] = 0
        for term in 0..<7:
          result.local[dest] += values[(i*7+term)*nt+t]
          result.localBound[dest] += bounds[(i*7+term)*nt+t]
  collect()
  if max(result.localBound) > bound:
    localOrdinary(request.extents,request.times,request.gaugeC1,energy,0.0,request.useGpu,
      ptrData(values),ptrData(bounds))
    collect()

proc nativeSquare(request: LoopRequest; budget: float64; component: var DeterministicPart) =
  var modes = 1
  for n in request.extents: modes *= n div 2+1
  let no = request.observables.len
  let nt = request.times.len
  var rates = newSeq[float64](modes)
  var marks = newSeq[float64](no*modes)
  component.square.setLen(no*nt)
  component.squareBound.setLen(no*nt)
  actionSquareSpectrum(request,sharedVertexStencils()[],ptrData(rates),ptrData(marks))
  if budget >= 0 and fv_gg_time_readout(ptrData(rates),ptrData(marks),ptrData(request.times),
      modes.csize_t,no.csize_t,nt.csize_t,budget,ptrData(component.square),ptrData(component.squareBound)) != 0:
    return
  for cell in component.squareBound.mitems: cell = 0
  when defined(gfrgHip):
    if request.useGpu and nt >= 12 and int64(modes)*nt.int64 >= 1 shl 20 and modes <= high(cint).int:
      let status = fv_gg_device_direct(ptrData(rates),ptrData(marks),ptrData(request.times),
        modes.cint,no.cint,nt.csize_t,ptrData(component.square))
      if status != hipSuccess:
        raise newException(LoopNumericalError,"HIP action-square heat projection failed: " & $fv_gg_device_error(status))
      return
  fv_gg_direct_heat(ptrData(rates),ptrData(marks),ptrData(request.times),modes.csize_t,no.csize_t,nt.csize_t,
    ptrData(component.square))

proc exactGauge(request: LoopRequest; channels: var seq[OrdinaryRows]; useWilsonFft: bool) =
  let nt = request.times.len
  var shape: array[4,cint]
  var error: array[512,char]
  let message = cast[cstring](addr error[0])
  for a, n in request.extents: shape[a] = n.cint
  for i, op in request.observables:
    channels[i].raw.setLen(nt)
    if useWilsonFft:
      let status = fv_loop_wilson_cubic_fft(ptrData(shape),ptrData(request.times),nt.cint,rectangle(op),
        cint(op == energyClover),0,cint(request.useGpu),ptrData(channels[i].raw),message,error.len.cint)
      if status != 0: raise newException(LoopNumericalError,$message)
      channels[i].source = "finite Wilson FFT cubic gauge coefficient"
    else:
      var spectra = newSeq[float64](nt*13)
      let status = fv_loop_ordinary_full_spectral(ptrData(shape),ptrData(request.times),nt.cint,
        request.gaugeC1,request.flowC1,rectangle(op),cint(op == energyClover),cint(request.useGpu),
        ptrData(spectra),message,error.len.cint)
      if status != 0: raise newException(LoopNumericalError,$message)
      for t in 0..<nt:
        for c in 0..<13: channels[i].raw[t] += spectra[13*t+c]
      channels[i].source = "finite spectral ordinary gauge coefficient"

proc evaluateOrdinary*(request: LoopRequest; scale, centerBound: openArray[float64]; latticeAllowance: float64;
                       species: openArray[NativeSeaSpecies]; weights: array[81,float64];
                       preparedSea: openArray[DeterministicSeaRows] = []): seq[OrdinaryRows] =
  ## Inputs use observable-major time rows. The center indicator is already
  ## normalized; the optional deterministic sea part uses raw units.
  let nt = request.times.len
  let no = request.observables.len
  if nt < 1 or no < 1 or scale.len != no*nt or centerBound.len notin [0,no*nt] or
      preparedSea.len notin [0,no]:
    raise newException(LoopNumericalError,"inconsistent ordinary coefficient grids")
  let bounded = request.usesBoundedOrdinary
  let wilsonFft = request.flowC1 == 0 and request.gaugeC1 == -1.0/12
  var sea: seq[DeterministicSeaRows]
  timed "ordinary/sea":
    sea = if preparedSea.len > 0: @preparedSea
          elif not bounded or seaAllowsOrbits(species): rawSea(request,species,weights)
          else: @[]
  for part in sea:
    if part.coefficient.len != nt or part.timeBound.len != nt:
      raise newException(LoopNumericalError,"inconsistent deterministic sea projection")
  let rawBudget = min(scale)*latticeAllowance/(if bounded: 6.0 else: 2.0)
  var part: DeterministicPart
  timed "ordinary/local":
    if wilsonFft: part = nativeLocal(request,max(0.0,rawBudget))
  if bounded:
    timed "ordinary/action square": nativeSquare(request,min(scale)*latticeAllowance/6,part)
    var remaining = newSeq[float64](scale.len)
    for i, a0 in scale:
      let c = if centerBound.len == 0: 0.0 else: centerBound[i]
      let s = if sea.len == 0: 0.0 else: sea[i div nt].timeBound[i mod nt]
      remaining[i] = latticeAllowance-c-(part.localBound[i]+part.squareBound[i]+s)/a0
    let sampledSpecies = if sea.len == 0: @species else: @[]
    timed "ordinary/residual": result = wilsonResidual(request,scale,remaining,sampledSpecies,weights)
    let label = if request.stratifiedCubics and sampledSpecies.len == 0:
      "heat-stratified residual cubics (level is log2 mean draws per stratum)"
      else: "sampled residual cubic gauge coefficient"
    for row in result.mitems:
      row.source = label
      if sampledSpecies.len == 0: row.seaReplicates.setLen(0)
  else:
    result.setLen(no)
    timed "ordinary/gauge": exactGauge(request,result,wilsonFft)
  for i, row in result.mpairs:
    if wilsonFft: row.localTimeBound.setLen(nt)
    if bounded: row.actionSquareTimeBound.setLen(nt)
    if sea.len > 0: row.seaTimeBound.setLen(nt)
    for t in 0..<nt:
      let k = i*nt+t
      if wilsonFft:
        row.raw[t] += part.local[k]
        row.localTimeBound[t] = part.localBound[k]/scale[k]
      if bounded:
        row.raw[t] += part.square[k]
        row.actionSquareTimeBound[t] = part.squareBound[k]/scale[k]
      if sea.len > 0:
        row.raw[t] += sea[i].coefficient[t]
        row.seaTimeBound[t] = sea[i].timeBound[t]/scale[k]

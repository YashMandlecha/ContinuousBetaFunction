## Exact spatial Wilson-flow cubic diagrams in the log-Landau convention.
## Finite periodic transforms use the stencils from legacy/_ordinary_fft.py
## and the Gauss readout of the five positive scalar heat families.
import std/[complex, math, tables]
import fv_position, fv_tree_local, loop_ordinary_fft_cpu, loop_ordinary_fft_stencil
import loop_ordinary_grid, loop_request, loop_rules
when defined(gfrgHip):
  import loop_ordinary_fft_gpu

type
  Matrix = array[16, float64]
  Mode = object
    phases: array[4, Complex64]
    rate: float64
    d, energy, ed, long: Matrix
  LineKind = enum initialLine, energyLine, appliedEnergyLine, responseLine, integratedLine
  RealBuffer = ptr UncheckedArray[float64]
  IntBuffer = ptr UncheckedArray[cint]
  WilsonCubic = object
    shape: MomentumIndex
    periods: array[4, int64]
    transform: OrdinaryFourier
    modes: seq[Mode]
    families: array[5, seq[PositionGroup]]
    initial: seq[float64]
    maxRate: float64
    when defined(gfrgHip):
      device: ptr CubicDevice

const
  LW = -1.0/12
  roundoff = 2.220446049250313e-16
  prefactors = [-4.0, -12, 12, 12, 24]
  external = [initialLine, responseLine, appliedEnergyLine, energyLine, appliedEnergyLine]

proc expm1(x: float64): float64 {.importc, header: "<math.h>", raises: [].}
proc logGamma(x: float64): float64 {.importc: "lgamma", header: "<math.h>", raises: [].}

proc ruleOrder(span: float64): int =
  if span.classify in {fcInf, fcNan}:
    raise newException(LoopNumericalError, "non-finite ordinary flow-time exponent span")
  if span <= 0: return 2
  let target = ln(roundoff)
  let positive = ln(2*E)+2*ln(1+span)
  let exponent = ln(span)
  result = 2
  while true:
    let n = float64(result)
    let degree = 2*n
    let bound = positive+4*logGamma(n+1)-ln(degree+1)-3*logGamma(degree+1)+
                (degree-1)*exponent+ln(span+degree)
    if bound <= target: return
    if result >= high(cint).int div 2:
      raise newException(LoopNumericalError, "ordinary cubic heat rule exceeds the native order range")
    inc result

proc positiveMean(rate, time: float64): float64 =
  if rate == 0: time else: -expm1(-rate*time)/rate

proc frequencyLine(solver: WilsonCubic; kind: LineKind; a,b: int;
                   heat: openArray[float64]; width: float64; field: var openArray[Complex64]) =
  let index = 4*a+b
  for i, mode in solver.modes:
    let scale =
      case kind
      of initialLine: heat[i]*mode.d[index]
      of energyLine: heat[i]*mode.energy[index]
      of appliedEnergyLine: heat[i]*mode.ed[index]
      of responseLine:
        (if a == b: heat[i] else: 0.0)-expm1(-width*mode.rate)*mode.long[index]
      of integratedLine: heat[i]*positiveMean(mode.rate, width)*mode.d[index]
    field[i] = scale*mode.phases[a]*mode.phases[b]

proc realLine(field: openArray[Complex64]; destination: var openArray[float64]) =
  var realNorm, imaginaryNorm = 0.0
  for i, value in field:
    realNorm = max(realNorm, abs(value.re))
    imaginaryNorm = max(imaginaryNorm, abs(value.im))
    destination[i] = value.re
  if imaginaryNorm > 128*roundoff*max(1.0, realNorm):
    raise newException(LoopNumericalError, "non-real phase-corrected ordinary FFT line")

proc inverseLine(solver: WilsonCubic; field: var openArray[Complex64]) =
  when defined(gfrgHip):
    if solver.device != nil:
      inverseCubicDevice(solver.device, field, 1)
      return
  inverseFourier(solver.transform, field)

proc makeLine(solver: WilsonCubic; kind: LineKind; a,b: int;
              heat: openArray[float64]; width: float64;
              field: var seq[Complex64]; destination: var openArray[float64]) =
  frequencyLine(solver, kind, a,b, heat, width, field)
  inverseLine(solver, field)
  realLine(field, destination)

proc positionLines(solver: WilsonCubic; kind: LineKind; heat: openArray[float64];
                   field: var seq[Complex64]; width = 0.0): seq[float64] =
  let volume = solver.modes.len
  result = newSeq[float64](10*volume)
  when defined(gfrgHip):
    if solver.device != nil:
      var batch = newSeq[Complex64](10*volume)
      for a in 0..3:
        for b in a..3:
          let row = symmetricIndex(a,b)*volume
          frequencyLine(solver, kind, a,b, heat, width, batch.toOpenArray(row,row+volume-1))
      inverseCubicDevice(solver.device, batch, 10)
      for channel in 0..<10:
        let row = channel*volume
        realLine(batch.toOpenArray(row,row+volume-1), result.toOpenArray(row,row+volume-1))
      return
  for a in 0..3:
    for b in a..3:
      let row = symmetricIndex(a,b)*volume
      makeLine(solver, kind, a,b, heat, width, field,
               result.toOpenArray(row,row+volume-1))

proc periodicProduct(solver: WilsonCubic; group: PositionGroup; left, right: openArray[float64];
                     values: var openArray[float64]) =
  when defined(gfrgHip):
    if solver.device != nil:
      productCubicDevice(solver.device, left, right, group.outer, group.starts, group.inner,
                         group.weight, values)
      return
  fv_position_bubble(ptrData(solver.periods), ptrData(left), ptrData(right),
                     int64(group.starts.len-1), ptrData(group.outer), ptrData(group.starts),
                     ptrData(group.inner), ptrData(group.weight), ptrData(values))

proc initialize(solver: var WilsonCubic; shape: MomentumIndex; energy: float64; clover, gpu: bool) =
  let volume = foldedOrdinaryGrid(shape).volume
  solver.shape = shape
  for i, n in shape: solver.periods[i] = int64(n)
  solver.transform = ordinaryFourier(shape)
  when defined(gfrgHip):
    if gpu and volume >= 256:
      solver.device = createCubicDevice(shape)
  solver.modes.setLen(volume)
  for linear in 0..<volume:
    var visits = linear
    var p, half, unit: AxisValues
    for a in countdown(3,0):
      let n = shape[a]
      var k = visits mod n
      visits = visits div n
      if k > (n-1) div 2: k -= n
      p[a] = (2*PI/float64(n))*float64(k)
      half[a] = 2*sin(p[a]/2)
      solver.modes[linear].phases[a] = complex(cos(p[a]/2), sin(p[a]/2))
      solver.modes[linear].rate += half[a]^2
    if linear == 0: continue
    let rate = solver.modes[linear].rate
    solver.maxRate = max(solver.maxRate, rate)
    let d = covariance(half, rate, LW, unit)
    let e = energyKernel(half, p, energy, clover)
    solver.modes[linear].d = d
    solver.modes[linear].energy = e
    solver.modes[linear].ed = multiply(e, d)
    for a in 0..3:
      for b in 0..3: solver.modes[linear].long[4*a+b] = unit[a]*unit[b]
  for i, kinds in [(fftEnergy,fftGauge), (fftEnergy,fftForce),
                    (fftForce,fftGauge), (fftForce,fftForce), (fftForce,fftCycledForce)]:
    solver.families[i] = fftPositionGroups(kinds[0], kinds[1], energy, clover, shape, i == 4, true)
  var field = newSeq[Complex64](volume)
  var bubble = newSeq[float64](volume)
  var unit = newSeq[float64](volume)
  for weight in unit.mitems: weight = 1
  let lines = positionLines(solver, initialLine, unit, field)
  solver.initial.setLen(volume)
  for group in fftPositionGroups(fftGauge,fftGauge,energy,clover,shape,false,false):
    periodicProduct(solver, group, lines, lines, bubble)
    for p, value in bubble: field[p] = complex(value, 0.0)
    inverseLine(solver, field)
    let a = group.a
    let b = group.b
    for p, mode in solver.modes:
      var projected = 0.0
      for i in 0..3: projected += mode.d[4*a+i]*mode.ed[4*i+b]
      let phased = field[p]*mode.phases[a]*mode.phases[b]
      solver.initial[p] += (6*float64(group.copies))*projected*phased.re

proc decay(solver: WilsonCubic; time: float64): seq[float64] =
  result = newSeq[float64](solver.modes.len)
  for i, mode in solver.modes: result[i] = exp(-time*mode.rate)

proc contract(solver: WilsonCubic; family: int; weight: float64;
              times, left, right: openArray[float64]; field: var seq[Complex64];
              exterior, bubble: var seq[float64]; responseTime = 0.0): float64 =
  for group in solver.families[family]:
    periodicProduct(solver, group, left, right, bubble)
    makeLine(solver, external[family], group.a,group.b, times, responseTime, field, exterior)
    var total = 0.0
    for i, value in bubble: total += value*exterior[i]
    result += float64(group.copies)*total
  result *= prefactors[family]*weight

proc evaluate(solver: WilsonCubic; time: float64; rule: GaussianRule): float64 =
  let volume = solver.modes.len
  var field = newSeq[Complex64](volume)
  var exterior, bubble = newSeq[float64](volume)
  let heat = decay(solver,time)
  for i, value in solver.initial: result += value*heat[i]*heat[i]
  let d = positionLines(solver,initialLine,heat,field)
  result += contract(solver,0,1,heat,d,d,field,exterior,bubble)
  for i, node in rule.nodes:
    let low = decay(solver,node*time)
    let high = decay(solver,(1+node)*time)
    let externalLow = decay(solver,(2-node)*time)
    let externalHigh = decay(solver,(1-node)*time)
    let left = positionLines(solver,initialLine,low,field)
    let right = positionLines(solver,initialLine,high,field)
    let weight = rule.weights[i]*time
    result += contract(solver,1,weight,externalHigh,right,right,field,exterior,bubble,(1-node)*time)
    result += contract(solver,2,weight,externalLow,left,left,field,exterior,bubble)
    result += contract(solver,3,weight*time*node/2,externalLow,left,left,field,exterior,bubble)
    result += contract(solver,3,weight*time*(1-node)/2,externalHigh,right,right,field,exterior,bubble)
    let generated = positionLines(solver,responseLine,low,field,node*time)
    let integrated = positionLines(solver,integratedLine,low,field,2*time*(1-node))
    result += contract(solver,4,weight/2,externalLow,generated,integrated,field,exterior,bubble)
  result *= time*time

proc fv_loop_wilson_cubic_fft*(shape: IntBuffer; times: RealBuffer; count: cint;
     energy: float64; clover, order, gpu: cint; output: RealBuffer; error: cstring;
     capacity: cint): cint =
  try:
    if count < 1 or order < 0 or order == 1:
      raise newException(LoopNumericalError, "invalid ordinary Wilson FFT grid or order")
    var resolved: MomentumIndex
    for i in 0..3: resolved[i] = int(shape[i])
    var solver: WilsonCubic
    when defined(gfrgHip):
      defer: destroyCubicDevice(solver.device)
    initialize(solver,resolved,energy,clover != 0,gpu != 0)
    var answers: Table[float64,float64]
    var rules: Table[int,GaussianRule]
    for i in 0..<int(count):
      let time = times[i]
      if time <= 0 or time.classify in {fcInf,fcNan,fcNegInf}:
        raise newException(LoopNumericalError, "ordinary Wilson FFT requires positive finite times")
      if not answers.hasKey(time):
        let n = if order == 0: ruleOrder(2*time*solver.maxRate) else: int(order)
        if not rules.hasKey(n): rules[n] = unitGauss(n)
        let value = evaluate(solver,time,rules[n])
        if value.classify in {fcInf,fcNan,fcNegInf}:
          raise newException(LoopNumericalError, "non-finite ordinary bosonic FFT contraction")
        answers[time] = value
      output[i] = answers[time]
  except CatchableError as exc:
    if error != nil and capacity > 0:
      let dest = cast[ptr UncheckedArray[char]](error)
      let count = min(exc.msg.len, int(capacity)-1)
      for i in 0..<count: dest[i] = exc.msg[i]
      dest[count] = '\0'
    result = 1

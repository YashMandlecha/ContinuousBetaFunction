## Shifted rectangular compact symbols following legacy/_holonomy.py and
## A/GENERAL_COEFFICIENTS.md. Project once onto the transverse frame shared by
## the rectangle actions. Centered marks use the exact plane-weight difference.
when defined(gfrgHip):
  import gfrg_hip
else:
  {.pragma: hippoHostDeviceInline, inline.}

type
  Reals = ptr UncheckedArray[float64]
  Ints = ptr UncheckedArray[cint]
  Vector4 = array[4, float64]
  Vector3 = array[3, float64]
  Matrix3 = array[3, Vector3]
  CompactMode {.bycopy.} = object
    rate, weight: Vector3
    logDet: float64
    status: cint

proc spectralSin(x: float64): float64 {.importc: "sin", header: "<math.h>".}
proc spectralSqrt(x: float64): float64 {.importc: "sqrt", header: "<math.h>".}
proc spectralAbs(x: float64): float64 {.importc: "fabs", header: "<math.h>".}
proc spectralHypot(x, y: float64): float64 {.importc: "hypot", header: "<math.h>".}
proc spectralLog(x: float64): float64 {.importc: "log", header: "<math.h>".}
proc spectralLog1p(x: float64): float64 {.importc: "log1p", header: "<math.h>".}
proc spectralExp(x: float64): float64 {.importc: "exp", header: "<math.h>".}
proc spectralExpm1(x: float64): float64 {.importc: "expm1", header: "<math.h>".}

{.push checks: off, stackTrace: off, lineTrace: off.}
proc diagonalize(a, frame: var Matrix3; scale: float64) {.hippoHostDeviceInline.} =
  for i in 0..2:
    for j in 0..2: frame[i][j] = float64(i == j)
  let threshold = 2.220446049250313e-16*scale
  for _ in 0..<32:
    var p = 0
    var q = 1
    var largest = spectralAbs(a[0][1])
    if spectralAbs(a[0][2]) > largest:
      q = 2
      largest = spectralAbs(a[0][2])
    if spectralAbs(a[1][2]) > largest:
      p = 1
      q = 2
      largest = spectralAbs(a[1][2])
    if largest <= threshold: break
    let off = a[p][q]
    let difference = a[q][q]-a[p][p]
    let gap = spectralHypot(difference, 2*off)
    let t = 2*off/(difference+(if difference < 0: -gap else: gap))
    let c = 1/spectralSqrt(1+t*t)
    let s = t*c
    a[p][p] = a[p][p]-t*off
    a[q][q] = a[q][q]+t*off
    a[p][q] = 0
    a[q][p] = 0
    for i in 0..2:
      if i != p and i != q:
        let first = c*a[i][p]-s*a[i][q]
        let second = s*a[i][p]+c*a[i][q]
        a[i][p] = first
        a[p][i] = first
        a[i][q] = second
        a[q][i] = second
      let first = c*frame[i][p]-s*frame[i][q]
      let second = s*frame[i][p]+c*frame[i][q]
      frame[i][p] = first
      frame[i][q] = second

proc makeCompactMode(p: Reals; gauge, flow, energy: float64; clover, centered: bool;
                     mode: var CompactMode) {.hippoHostDeviceInline.} =
  mode.status = 0
  var h {.noinit.}: Vector4
  var u {.noinit.}: Vector4
  var v {.noinit.}: Vector4
  var norm = 0.0
  var pivot = 0
  for i in 0..3:
    h[i] = 2*spectralSin(p[i]/2)
    u[i] = h[i]*h[i]
    norm = norm+u[i]
    if u[i] > u[pivot]: pivot = i
  if not (norm > 0):
    mode.status = 1
    return
  let inverse = 1/spectralSqrt(norm)
  var mean, cloverMean = 0.0
  for i in 0..3:
    v[i] = h[i]*inverse
    mean = mean+u[i]*u[i]/norm
    cloverMean = cloverMean+u[i]*(1-u[i]/4)/norm

  # Householder map from the pivot axis to v. On v-perp the two pieces
  # proportional to v in the full plane square vanish, leaving its diagonal.
  var reflector {.noinit.}: Vector4
  for i in 0..3: reflector[i] = v[i]
  let sign = if v[pivot] < 0: -1.0 else: 1.0
  reflector[pivot] = reflector[pivot]+sign
  let coefficient = 1/(1+spectralAbs(v[pivot]))
  var base {.noinit.}: array[3, Vector4]
  var column = 0
  for i in 0..3:
    if i == pivot: continue
    for j in 0..3:
      base[column][j] = -coefficient*reflector[i]*reflector[j]
    base[column][i] = base[column][i]+1
    inc column
  var restricted {.noinit.}: Matrix3
  var frame {.noinit.}: Matrix3
  for a in 0..2:
    for b in a..2:
      var entry = 0.0
      for i in 0..3: entry = entry+u[i]*base[a][i]*base[b][i]
      restricted[a][b] = entry
      restricted[b][a] = entry
  diagonalize(restricted, frame, norm)
  mode.logDet = -2*spectralLog(norm)
  for a in 0..2:
    let lambda = mean+restricted[a][a]
    let covariance = 1-gauge*lambda
    if not (covariance > 0):
      mode.status = 2
      return
    mode.logDet = mode.logDet-spectralLog1p(-gauge*lambda)
    mode.rate[a] = 2*norm*(1-flow*lambda)
    var mark {.noinit.}: float64
    if clover:
      var diagonal, projection = 0.0
      for i in 0..3:
        var f = 0.0
        for b in 0..2: f = f+base[b][i]*frame[b][a]
        let weight = if centered: u[i] else: 1-u[i]/4
        diagonal = diagonal+f*f*weight
        projection = projection+v[i]*weight*f
      if centered:
        let quartic = mean*diagonal-projection*projection
        mark = (gauge-0.25)*lambda+quartic/16
      else:
        mark = cloverMean*diagonal-projection*projection
    elif centered:
      mark = (gauge-energy)*lambda
    else:
      mark = 1-energy*lambda
    mode.weight[a] = mark/covariance

proc compactTime(mode: ptr CompactMode; age: float64; centered: bool): float64
    {.hippoHostDeviceInline.} =
  result = 0
  for a in 0..2:
    let x = -age*mode.rate[a]
    let heat = mode.weight[a]*spectralExp(x)
    result = result+(if centered: heat+spectralExpm1(x) else: heat)
{.pop.}

when defined(gfrgHip):
  include loop_compact_spectral_gpu

proc fv_compact_rectangular_blocks*(rows, nt, clover, centered, gpu: cint;
    gauge, flow, energy: float64; momentum, times, logs,
    trace: Reals): cint =
  if rows < 0 or nt < 0: return 1
  when defined(gfrgHip):
    if gpu != 0 and int(rows)*max(1, int(nt)) >= 2048:
      return compactSpectralGpu(int(rows), int(nt), clover, centered, gauge, flow,
                                energy, momentum, times, logs, trace)
  for row in 0..<int(rows):
    var mode: CompactMode
    makeCompactMode(cast[Reals](addr momentum[4*row]), gauge, flow, energy,
                    clover != 0, centered != 0, mode)
    if mode.status != 0: return mode.status
    logs[row] = mode.logDet
    for j in 0..<int(nt): trace[row*int(nt)+j] = compactTime(addr mode,times[j],centered != 0)
  0

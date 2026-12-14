## Shared real folded-determinant readout. Each stage uses nonoverlapping
## scratch for one point and returns relative logs against the half sheet.
when defined(gfrgHip):
  import gfrg_hip
  template seaWindInline(fn: untyped): untyped = hippoHostDeviceInline(fn)
else:
  template seaWindInline(fn: untyped): untyped = fn

proc windSin(x: float64): float64 {.importcpp: "sin(@)", header: "<math.h>".}
proc windAbs(x: float64): float64 {.importcpp: "fabs(@)", header: "<math.h>".}
proc windLog(x: float64): float64 {.importcpp: "log(@)", header: "<math.h>".}
proc windExp(x: float64): float64 {.importcpp: "exp(@)", header: "<math.h>".}
proc windExpm1(x: float64): float64 {.importcpp: "expm1(@)", header: "<math.h>".}
proc windLog1p(x: float64): float64 {.importcpp: "log1p(@)", header: "<math.h>".}

proc regular(x: float64; rule: ptr WindRule): float64 {.seaWindInline.} =
  if rule.degree > 0:
    var poly = 0.0
    for j in countdown(int(rule.degree)-1,1):
      poly = rule.series[j]+x*poly
    return x*poly
  var term = x
  result = x
  for k in 2..<20:
    term = term*(-x/float64(k))
    let inc = term/float64(k)
    result = result+inc
    if windAbs(inc) <= 1e-18*windAbs(result): break

proc positiveE1(x: float64; rule: ptr WindRule): float64 {.seaWindInline.} =
  if x <= 1: return regular(x, rule)-windLog(x)-0.5772156649015329
  var b = x+1
  var c = 1e300
  var d = 1/b
  result = d
  for k in 1..<256:
    let a = -float64(k*k)
    b = b+2
    d = 1/(a*d+b)
    c = b+a/c
    let ratio = c*d
    result = result*ratio
    if windAbs(ratio-1) <= 4e-16: break
  result = result*windExp(-x)

proc pairChange(a,b,refA,refB: float64): float64 {.seaWindInline.} =
  a*refB+(refA+a)*b

proc windingAxis(rule: ptr WindRule; labels, slot: int; angle: float64;
                 soft, changes, harmonic: F) {.seaWindInline.} =
  let
    a = slot div labels
    nt = int(rule.nt)
    nw = int(rule.nw)
    ns = int(rule.ns)
    extent = float64(rule.extent[a])
  let origin = windSin(PI*(angle-0.5))
  let x = -2*(origin*origin)
  var previous = 0.0
  var current = x
  for k in 0..<nw-1:
    harmonic[k] = current
    let next = (2+2*x)*current-previous+2*x
    previous = current
    current = next
  for k in 0..<rule.softCount[a]:
    let idx = float64(rule.softIndex[a*ns+k])
    let s = windSin((2*PI/extent)*(idx+angle))
    let c = windSin((2*PI/extent)*(extent/4-idx-angle))
    let factor = if rule.naik >= 0: 1+rule.naik*s*s else: rule.atOne-rule.naik*c*c
    soft[slot*ns+k] = s*factor
  for q in 0..<nt:
    let axisQ = a*nt+q
    var heatDelta, softDelta: float64
    for k in 0..<rule.count[axisQ]:
      heatDelta = heatDelta+rule.winding[axisQ*nw+1+k]*harmonic[k]
    if q >= rule.low:
      for k in 0..<rule.softCount[a]:
        let f = soft[slot*ns+k]
        let h = f*f
        let diff = rule.time[q]*(h-rule.refSoft[a*ns+k])
        let old = rule.refExp[axisQ*ns+k]
        softDelta = softDelta+(if diff >= -32: old*windExpm1(-diff) else: windExp(-rule.time[q]*h)-old)
    changes[2*nt*slot+q] = heatDelta
    changes[(2*slot+1)*nt+q] = softDelta

proc windingPair(rule: ptr WindRule; labels, slot: int; changes, pairs, linear: F)
    {.seaWindInline.} =
  let
    nt = int(rule.nt)
    side = slot div (labels*labels)
    a = (slot div labels) mod labels
    b = slot mod labels
  let left = (2*side*labels+a)*2*nt
  let right = ((2*side+1)*labels+b)*2*nt
  var lin = 0.0
  for q in 0..<nt:
    let i = 4*q+2*side
    var full = pairChange(changes[left+q], changes[right+q],
                          rule.hardHeat[i],rule.hardHeat[i+1])
    var sub = pairChange(changes[left+nt+q],changes[right+nt+q],
                         rule.softHeat[i],rule.softHeat[i+1])
    let other = 4*q+2*(1-side)
    let fw = -rule.weight[q]*full
    let sw = rule.weight[q]*sub
    lin = lin+(fw*(rule.hardHeat[other]*rule.hardHeat[other+1]) +
               sw*(rule.softHeat[other]*rule.softHeat[other+1]))
    if side == 0:
      full = fw
      sub = sw
    pairs[(2*slot)*nt+q] = full
    pairs[(2*slot+1)*nt+q] = sub
  linear[slot] = lin

proc windingSheet(rule: ptr WindRule; labels, j: int; group: bool;
                  theta: F; sheets: I; soft, changes, pairs, linear: F): float64
    {.seaWindInline.} =
  let nt = int(rule.nt)
  let ns = int(rule.ns)
  var pos {.noinit.}: array[4,int]
  var half = true
  for a in 0..<4:
    pos[a] = int(sheets[4*j+a])
    if theta[a*labels+pos[a]] != 0.5: half = false
  if half: return 0.0
  let first = pos[0]*labels+pos[1]
  let last = (labels+pos[2])*labels+pos[3]
  var integral = 0.0
  if group:
    var cross = 0.0
    for q in 0..<nt:
      cross = cross+(pairs[2*first*nt+q]*pairs[2*last*nt+q] +
                     pairs[(2*first+1)*nt+q]*pairs[(2*last+1)*nt+q])
    integral = linear[first]+linear[last]+cross
  else:
    for q in 0..<nt:
      var change = 0.0
      for softPart in 0..int(q >= rule.low):
        let reference = if softPart == 0: rule.hardHeat else: rule.softHeat
        var full = 1.0
        var delta = 0.0
        for a in 0..<4:
          let r = reference[4*q+a]
          let v = changes[(2*(a*labels+pos[a])+softPart)*nt+q]
          delta = delta*r+full*v
          full = full*(r+v)
        change = change+(if softPart == 0: delta else: -delta)
      integral = integral-rule.weight[q]*change
  var softLog = rule.refE1
  for i0 in 0..<rule.softCount[0]:
    for i1 in 0..<rule.softCount[1]:
      for i2 in 0..<rule.softCount[2]:
        for i3 in 0..<rule.softCount[3]:
          var f {.noinit.}: array[5, float64]
          f[0] = rule.mass
          f[1] = soft[pos[0]*ns+i0]
          f[2] = soft[(labels+pos[1])*ns+i1]
          f[3] = soft[(2*labels+pos[2])*ns+i2]
          f[4] = soft[(3*labels+pos[3])*ns+i3]
          var gap = 0.0
          for v in f: gap = gap+v*v
          let y = rule.start*gap
          if y == 0:
            var largest = 0.0
            for v in f:
              let a = windAbs(v)
              if a > largest: largest = a
            if largest == 0: softLog = NegInf
            else:
              var scale = 0.0
              for v in f:
                let relative = v/largest
                scale = scale+relative*relative
              softLog = softLog+(windLog(rule.start)+2*windLog(largest)+windLog(scale) +
                                (if rule.degree == 0: 0.5772156649015329 else: 0.0))
          elif rule.refDen > 0 and y <= 1:
            let ratio = (gap-rule.refDen)/rule.refDen
            let logRatio = if windAbs(ratio)<=0.5: windLog1p(ratio) else: windLog(gap)-windLog(rule.refDen)
            softLog = logRatio+rule.refReg-regular(y,rule)
          elif rule.degree > 0:
            softLog = softLog+(windLog(y)-regular(y,rule))
          else:
            softLog = softLog-positiveE1(y,rule)
  softLog+integral

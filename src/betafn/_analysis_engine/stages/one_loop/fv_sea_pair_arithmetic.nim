## HISQ two-route Ward-controlled pair arithmetic shared by CPU and HIP.
## See analytical_reductions/05_ordinary_sea.md and _sea_sample.py.
import fv_sea_paths

when defined(gfrgHip):
  import gfrg_hip
  template seaPairInline(fn: untyped): untyped = hippoHostDeviceInline(fn)
else:
  template seaPairInline(fn: untyped): untyped = fn

proc pairSin(x: float64): float64 {.importcpp: "sin(@)", header: "<math.h>".}
proc pairCos(x: float64): float64 {.importcpp: "cos(@)", header: "<math.h>".}
proc pairLog(x: float64): float64 {.importcpp: "log(@)", header: "<math.h>".}

proc dispersion(x, z: float64): float64 {.seaPairInline.} =
  let s = pairSin(x)
  result = s * (1.0 + z*s*s)

proc ward(mass2, z: float64, momentum, step: array[4, float64],
          tensor: var array[16, float64]) {.seaPairInline.} =
  var base {.noinit.}: array[4, float64]
  var plus {.noinit.}: array[4, float64]
  var minus {.noinit.}: array[4, float64]
  var den = mass2
  for i in 0..<4:
    let
      a = dispersion(momentum[i], z)
      b = dispersion(momentum[i]+step[i], z)
      c = dispersion(momentum[i]-step[i], z)
    base[i] = a*a
    plus[i] = b*b
    minus[i] = c*c
    den = den + (base[i])
  for i in 0..<4:
    for j in 0..i:
      var rest = mass2
      for a in 0..<4:
        if a != i and a != j:
          rest = rest + (base[a])
      if i == j:
        tensor[5*i] = -(pairLog((rest+plus[i])/den) + pairLog((rest+minus[i])/den)) /
                       (4.0*step[i]*step[i])
      else:
        let
          pp = rest + plus[i] + plus[j]
          pm = rest + plus[i] + minus[j]
          mm = rest + minus[i] + minus[j]
          mp = rest + minus[i] + plus[j]
          value = -(pairLog(pp/pm)+pairLog(mm/mp))/(16.0*step[i]*step[j])
        tensor[4*i+j] = value
        tensor[4*j+i] = value

proc routedSeaPair(row: int; momenta, loops, weights: Doubles;
                   step: array[4, float64]; mass2, eps: float64;
                   tensors: Doubles) {.seaPairInline.} =
  let z = (1.0+eps)/6.0
  var
    p {.noinit.}: array[4, float64]
    k {.noinit.}: array[4, float64]
    s {.noinit.}: array[4, float64]
    c {.noinit.}: array[4, float64]
    naik {.noinit.}: array[4, float64]
    inner {.noinit.}: array[16, float64]
    outer {.noinit.}: array[16, float64]
    baseWard {.noinit.}: array[16, float64]
    pair {.noinit.}: array[16, float64]
    control {.noinit.}: array[16, float64]
    path {.noinit.}: array[64, float64]
    softMass = mass2
  for a in 0..<4:
    p[a] = momenta[4*row+a]
    k[a] = loops[4*row+a]
    s[a] = pairSin(0.5*p[a])
    c[a] = pairCos(p[a])
    naik[a] = -(1.0+eps)/24.0*(1.0+2.0*c[a])
    softMass = softMass + (4.0*s[a]*s[a]+step[a]*step[a])
  template first(a: untyped): Doubles = cast[Doubles](addr a[0])
  var doubleCos {.noinit.}: array[4, float64]
  for a in 0..<4: doubleCos[a] = 2*c[a]*c[a]-1
  fillSeaPaths(s, c, doubleCos, eps, first(inner), first(outer), first(path))
  ward(softMass, z, k, step, baseWard)
  for i in 0..<16:
    pair[i] = 0.0
    control[i] = 0.0
  for route in 0..<2:
    let weight = weights[2*row+route]
    var
      other {.noinit.}: array[4, float64]
      f {.noinit.}: array[4, float64]
      g {.noinit.}: array[4, float64]
      contactAmp {.noinit.}: array[4, float64]
      diagonal {.noinit.}: array[4, float64]
      vertex {.noinit.}: array[16, float64]
      product {.noinit.}: array[16, float64]
      otherWard {.noinit.}: array[16, float64]
      d = mass2
      e = mass2
      trace = mass2
    for a in 0..<4:
      other[a] = if route == 0: k[a]+p[a] else: k[a]-p[a]
      let
        incoming = if route == 0: k[a] else: other[a]
        outgoing = if route == 0: other[a] else: k[a]
        mid = incoming + 0.5*p[a]
      f[a] = dispersion(incoming, z)
      g[a] = dispersion(outgoing, z)
      d = d + (f[a]*f[a])
      e = e + (g[a]*g[a])
      trace = trace + (f[a]*g[a])
      for b in 0..<4:
        vertex[4*a+b] = pairCos(mid)*outer[4*a+b]
      vertex[5*a] = vertex[5*a] + (naik[a]*pairCos(3.0*mid))
      contactAmp[a] = f[a]*pairSin(incoming)
      diagonal[a] = f[a]*pairSin(3.0*incoming)*naik[a]*(1.0+2.0*c[a])
    ward(softMass, z, other, step, otherWard)
    for a in 0..<4:
      for b in 0..<4:
        var value = 0.0
        for j in 0..<4:
          let tr = if a == j: trace else: 0.0
          value = value + (((f[a]*g[j]+g[a]*f[j]-tr)/(d*e))*vertex[4*j+b])
        product[4*a+b] = value
    for a in 0..<4:
      for b in 0..<4:
        let i = 4*a+b
        var bubble, contact = 0.0
        for j in 0..<4:
          bubble = bubble + (vertex[4*j+a]*product[4*j+b])
          contact = contact + ((contactAmp[j]/d)*path[16*j+i])
        if a == b:
          contact = contact + (diagonal[a]/d)
        pair[i] = pair[i] + (weight*(bubble+contact))
        control[i] = control[i] + (0.5*weight*(baseWard[i]+otherWard[i]))
  var left {.noinit.}: array[16, float64]
  for a in 0..<4:
    for b in 0..<4:
      var value = 0.0
      for j in 0..<4:
        value = value + ((0.5*inner[4*j+a])*pair[4*j+b])
      left[4*a+b] = value
  for a in 0..<4:
    for b in 0..<4:
      var value = 0.0
      for j in 0..<4:
        value = value + (left[4*a+j]*inner[4*j+b])
      tensors[16*row+4*a+b] = value-control[4*a+b]

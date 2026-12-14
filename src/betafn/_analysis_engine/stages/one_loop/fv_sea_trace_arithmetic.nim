## Wilson-heated transverse trace of a HISQ bubble or contact insertion.
import fv_sea_gpu_common

when defined(gfrgHip):
  import gfrg_hip
  template seaTraceInline(fn: untyped): untyped = hippoHostDeviceInline(fn)
else:
  template seaTraceInline(fn: untyped): untyped = fn

type
  SeaTraceKernel = object
    d, av, lc, m, u: array[4, float64]
    offset, hm, vk, norm: float64
  SeaTrace = object
    diagonal: array[4, float64]
    cloverRank: float64

proc seaTraceSqrt(x: float64): float64 {.importcpp: "sqrt(@)", header: "<math.h>".}

proc prepareSeaTrace(h: array[4, float64]; norm, gauge: float64): SeaTraceKernel
    {.seaTraceInline, noinit.} =
  result.norm = norm
  result.offset = 0.0
  result.hm = 0.0
  result.vk = 0.0
  let root = seaTraceSqrt(norm)
  for a in 0..<4:
    let u = h[a]*h[a]
    result.u[a] = u
    result.offset = result.offset+(u/norm)*u
    result.m[a] = 1-u/4
    result.hm = result.hm+(u/norm)*result.m[a]
  var ck = 0.0
  for a in 0..<4:
    let v = h[a]/root
    result.d[a] = 1/(1-gauge*(result.u[a]+result.offset))
    result.av[a] = result.d[a]*v
    result.vk = result.vk+v*result.av[a]
    ck = ck+result.av[a]*(result.m[a]*v)
  for a in 0..<4:
    let v = h[a]/root
    result.lc[a] = result.d[a]*result.m[a]*v-result.av[a]*(ck/result.vk)

proc contractSeaTrace(kernel: SeaTraceKernel; pi: SeaView[float64]): SeaTrace
    {.seaTraceInline, noinit.} =
  var pa {.noinit.}, atp {.noinit.}: array[4, float64]
  result.cloverRank = 0.0
  for a in 0..<4:
    pa[a] = 0.0
    atp[a] = 0.0
    for b in 0..<4:
      pa[a] = pa[a]+pi[4*a+b]*kernel.av[b]
      atp[a] = atp[a]+kernel.av[b]*pi[4*b+a]
      result.cloverRank = result.cloverRank+kernel.lc[a]*pi[4*a+b]*kernel.lc[b]
  var apa = 0.0
  for a in 0..<4: apa = apa+kernel.av[a]*pa[a]
  for a in 0..<4:
    let d = kernel.d[a]
    let ak = kernel.av[a]/kernel.vk
    result.diagonal[a] = d*d*pi[5*a]-d*ak*(pa[a]+atp[a])+ak*ak*apa

proc evaluateSeaTrace(kernel: SeaTraceKernel; part: SeaTrace; energy: float64): float64
    {.seaTraceInline.} =
  let clover = energy == 999.0
  for a in 0..<4:
    let marker = if clover: kernel.m[a]*kernel.hm else: 1-energy*(kernel.u[a]+kernel.offset)
    result = result+marker*part.diagonal[a]
  if clover: result = result-part.cloverRank
  result = result/kernel.norm

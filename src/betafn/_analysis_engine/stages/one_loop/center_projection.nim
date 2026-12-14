## Center-only contractions and finite surface terms. The order of pairs
## is (01,02,03,12,13,23), as in CenterLattice.
import std/math

type D = ptr UncheckedArray[float64]
proc expm1(x: float64): float64 {.importc,header:"<math.h>",noSideEffect.}

func secondIntegral(x, heat: float64): float64 {.inline.} =
  if x < 0.01:
    return 0.5+x*(-1.0/3+x*(1.0/8+x*(-1.0/30+x*(1.0/144-x/840))))
  (-expm1(-x)-heat*x)/(x*x)

proc fv_center_time_sum*(values, times, weights: D; rows, nt, measures, columns: int;
                         planar: cint; output: D) =
  for i in 0..<nt:
    let t = times[i]
    for k in 0..<rows:
      let offset = k*columns
      let norm = values[offset]
      let x = norm*t
      let heat = exp(-x)
      if planar!=0:
        let restore = heat*t*t*secondIntegral(x,heat)*values[offset+2]
        let nobs = (columns-3) div 5
        for o in 0..<nobs:
          let a = offset+3+5*o
          var poly = values[a+4]
          for j in countdown(3,0): poly = x*poly+values[a+j]
          let e = heat*heat*poly+restore
          for m in 0..<measures:
            output[(i*measures+m)*nobs+o] += e*weights[k*measures+m]
      else:
        let twice = 2*x
        let first = if twice==0: t else: -t*expm1(-twice)/twice
        let second = t*t*secondIntegral(twice,exp(-twice))
        let mixed = -expm1(-x)/norm
        let e = values[offset+1]*second+values[offset+2]*mixed*mixed/2-values[offset+3]*first/2
        for m in 0..<measures: output[i*measures+m] += e*weights[k*measures+m]

proc fv_center_project*(times, flatW, flatQ, weight, energy, mean: D;
                        nt: int; volume: float64; w2,w4,q2,q4: D) =
  let root = sqrt(volume)
  for i in 0..<4: w2[i*5] = 2*flatW[i*2]/root
  # The commuting rank-one projections and the Gram-matched plane defect
  # use the same six directions and the same projected SU(3) matrix basis.
  template quartic(flat, nc: D; base, ncbase: int; scale, shift: float64; dest: D; row: int) =
    var r, z: float64
    var pair = 0
    for i in 0..<4:
      for j in i+1..<4:
        let mixed = flat[base+2*(4+pair)+1]
        r += mixed
        z += nc[ncbase+pair]-(2*(flat[base+2*i+1]+flat[base+2*j+1])+mixed)/3
        inc pair
    r /= 6
    dest[row] = r*scale
    dest[row+1] = -2*r/3*scale
    dest[row+2] = (z/3+shift)*scale
  quartic(flatW,weight,0,0,1/volume,0.0,w4,0)
  for t in 0..<nt:
    let alpha = times[t]*times[t]/volume
    for i in 0..<4: q2[t*16+i*5] = 2*alpha/root*flatQ[t*20+2*i]
    quartic(flatQ,energy,t*20,t*6,alpha/volume,mean[t],q4,t*3)

proc fv_center_reduce*(times,w2,b4,q2,q4,action8,obs8,residues: D; nt: int;
                       volume,s,f,o: float64; dest: D) =
  let ell2 = sqrt(volume)
  let ar = residues[0]
  let br = residues[1]
  let bu = residues[2]
  let aq = residues[3]
  let bq = residues[4]
  let surface = residues[5]
  let w = (w2[0]+w2[5]+w2[10]+w2[15])/4
  let kg = (17*action8[0]-53*action8[1]+272*action8[2])/(23040*volume)
  let ab = (b4[0]+6*s*w-27*kg)*ar+s*s*aq/2
  let bb = (b4[0]+6*s*w)*br+b4[1]*bu-kg*(27*br-18*bu)+s*s*bq/2
  for i in 0..<nt:
    let t = times[i]
    let alpha = t*t/volume
    let lam = t/ell2
    let q = (q2[16*i]+q2[16*i+5]+q2[16*i+10]+q2[16*i+15])/4
    var product: float64
    for a in 0..<4:
      for b in 0..<4: product += q2[16*i+a*4+b]*w2[b*4+a]
    let traces = 16*q*w
    let drift = alpha*lam
    let r4 = q4[3*i]+alpha*b4[0]-(traces+2*product)/24+
             drift*(18*(s-o-f)-3/(8*ell2)+18*w)+alpha*lam*lam*27
    let u4 = q4[3*i+1]+alpha*b4[1]-(traces/4-product)/9+
             drift*(-12*(s-o-f)+1/(4*ell2))-alpha*lam*lam*18
    let z4 = q4[3*i+2]+alpha*b4[2]+drift*(50*(s-o-f)+5/(6*ell2)+4*w)+alpha*lam*lam*102
    let ds = (obs8[1]-2*action8[1])*(alpha/volume)
    let dc = (obs8[2]-2*action8[2])*(alpha/volume)
    let star = (obs8[0]-2*action8[0])*(alpha/volume)+16*dc
    let k = (17*star-53*ds)/23040
    let eta = alpha*((2*s-o)*w+18*lam*s)-q*s
    let xi = alpha*(3*s*s/2-o*s)
    let r = r4+27*k+6*eta
    let u = u4-18*k
    let a3p = alpha*(o-3*s/2)
    dest[i] = q-alpha*w/2-18*drift+6*a3p
    dest[nt+i] = -a3p
    dest[2*nt+i] = -w-6*s
    dest[3*nt+i] = s
    dest[4*nt+i] = r
    dest[5*nt+i] = u+star/990
    dest[6*nt+i] = 8*z4-48*k+star*(32.0/396)+eta*(32.0/3)
    dest[7*nt+i] = ds-13*star/33
    dest[8*nt+i] = dc-7*star/99
    dest[9*nt+i] = star/396-eta
    dest[10*nt+i] = xi
    dest[11*nt+i] = -alpha*bb/2-star*surface/396
    dest[12*nt+i] = r*ar+xi*aq
    dest[13*nt+i] = r*br+u*bu+xi*bq-alpha*ab

proc fv_loop_center_reduce_request*(shape: ptr array[4,int64]; times,w2,b4,q2,q4: D;
    nt: cint; gauge,flow,energy: float64; clover: cint; output: D): cint
 =
  if nt < 1: return 1
  var volume = 1.0
  for length in shape[]:
    if length < 1: return 1
    volume *= float64(length)
  let root = sqrt(volume)
  let s = -(1+12*gauge)/(12*root)
  let f = -(1+12*flow)/(12*root)
  let o = if clover != 0: -1/(3*root) else: -(1+12*energy)/(12*root)
  let g8 = [1+12*gauge, -12*gauge, 0.0]
  let o8 = if clover != 0: [0.0,0.0,1.0] else: [1+12*energy,-12*energy,0.0]
  const eulerGamma = 0.577215664901532860606512090082402431
  let ar = 4.0/81
  let br = ar*(eulerGamma+2*ln(3.0)-ln(2.0)-3)
  let residues = [ar,br,2.0/27,693.0/16*ar,693.0/16*br-9.0/20,
                  3*br/10+4.0/135-2.0*ln(4.0/3)/15]
  template buffer(row: untyped): D = cast[D](unsafeAddr row[0])
  fv_center_reduce(times,w2,b4,q2,q4,buffer(g8),buffer(o8),buffer(residues),
                   int(nt),volume,s,f,o,output)
  0

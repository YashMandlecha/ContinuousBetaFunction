## Signed Wilson heat polynomial on each real planar color block.
import std/math

type
  RealBuf = ptr UncheckedArray[float64]
  IdxBuf = ptr UncheckedArray[int64]

func first(n: int): int = n*(n+1) div 2

proc planar[N: static[int]](symbols: RealBuf; indices: IdxBuf; entries, rows, actions: int;
    half, cosine, norm, free, inverse: RealBuf; gauge, wilson: int; observables: IdxBuf;
    nobs: int; metric, damping: RealBuf; copies: float64; output, scratch: RealBuf) =
  type Mat = array[N*N,float64]
  const colors = N div 4
  proc product(dest: var Mat; a,b: Mat; sign = 1.0) {.inline.} =
    for i in 0..<N:
      for k in 0..<N:
        let aik = sign*a[i*N+k]
        for j in 0..<N: dest[i*N+j] += aik*b[k*N+j]
  proc trace(a,b: Mat): float64 {.inline.} =
    for i in 0..<N:
      for j in 0..<N: result += a[i*N+j]*b[j*N+i]
  proc traceDifference(a,b,c: Mat): float64 {.inline.} =
    for i in 0..<N:
      for j in 0..<N: result += (a[i*N+j]-b[i*N+j])*c[j*N+i]
  let metricMat = cast[ptr UncheckedArray[Mat]](metric)
  let stencil = cast[ptr UncheckedArray[Mat]](scratch)
  for p in 0..<rows:
    let h = norm[p]
    let outRow = p*(3+5*nobs)
    for e in 0..<entries:
      let d = indices[3*e]
      let i = indices[3*e+1]
      let j = indices[3*e+2]
      let val = symbols[p*entries+e]
      stencil[d][i*N+j] = val
      stencil[d][j*N+i] = val
    var cov: array[15,Mat]
    for i in 0..<4:
      for j in 0..<4:
        for c in 0..<colors:
          let ij = (i*colors+c)*N+j*colors+c
          cov[0][ij] = inverse[p*16+i*4+j]
          for a in 0..<actions: stencil[5*a][ij] = free[(p*actions+a)*16+i*4+j]
    let g = 5*gauge
    let f = 5*wilson
    var vertices, constant: array[4,Mat]
    var linear: array[2,Mat]
    for j in 0..<4: product(vertices[j],cov[0],stencil[g+j+1],-1)
    for d in 1..4:
      for j in 1..d: product(cov[first(d)],vertices[j-1],cov[first(d-j)])
    for j in 1..4:
      output[outRow+1] += copies*float64(j)*trace(cov[first(4-j)],stencil[g+j])/8
    var mixed: array[N*colors,float64]
    for a in 0..<N:
      for k in 0..<colors:
        for j in 0..<4:
          mixed[a*colors+k] += stencil[f+1][a*N+j*colors+k]*half[4*p+j]
        mixed[a*colors+k] /= sqrt(h)
    var transfer: float64
    for i in 0..<4:
      for j in 0..<4:
        for c in 0..<colors:
          for k in 0..<colors:
            transfer += inverse[p*16+i*4+j]*mixed[(i*colors+c)*colors+k]*mixed[(j*colors+c)*colors+k]
    output[outRow+2] += copies*transfer
    for j in 0..<4:
      for x in 0..<N*N: constant[j][x] = -stencil[f+j+1][x]
    for j in 0..<2:
      for x in 0..<N*N: linear[j][x] = float64(j+1)*stencil[f+j+1][x]
    for j in 2..4: product(constant[j-1],metricMat[0],stencil[f+j-2],-1)
    product(constant[3],metricMat[1],stencil[f],-1)
    product(linear[1],metricMat[2],stencil[f],-1)
    for a in 0..<N:
      let i = a div colors
      for b in 0..<N:
        let j = b div colors
        let x = a*N+b
        let index = (i*colors+a mod colors)*colors+b mod colors
        const stride = 4*colors*colors
        let hh = half[p*4+i]*half[p*4+j]
        let ch = cosine[p*4+i]*half[p*4+j]
        constant[0][x] += ch*damping[index]
        constant[1][x] += hh*damping[stride+index]
        constant[3][x] += hh*damping[2*stride+index]-metricMat[3][x]
        linear[0][x] += ch*damping[3*stride+index]
        linear[1][x] += hh*damping[4*stride+index]
        for k in 0..<4: constant[k][x] /= h
        for k in 0..<2: linear[k][x] /= h*h
    for d in 1..4:
      for power in 1..d:
        var source: Mat
        for j in 1..d:
          if power-1 <= d-j:
            product(source,constant[j-1],cov[first(d-j)+power-1])
          if j>=3 and power>=2 and power<=d-j+2:
            product(source,linear[j-3],cov[first(d-j)+power-2])
        for i in 0..<N:
          for j in 0..<N:
            cov[first(d)+power][i*N+j] = (source[i*N+j]+source[j*N+i])/float64(power)
    for o in 0..<nobs:
      let e = 5*observables[o]
      let dest = outRow+3+5*o
      for j in 0..4:
        for power in 0..<5-j:
          let k = first(4-j)+power
          # At t=0, Tr(K_g C)=rank of the fixed transverse subspace.
          # Its positive-degree coefficients vanish before color summation.
          let markedTrace = if power==0: traceDifference(stencil[e+j],stencil[g+j],cov[k])
                            else: trace(stencil[e+j],cov[k])
          output[dest+power] += copies*markedTrace/2
          if j>=3: output[dest+power+1] -= copies*float64(j-2)*trace(stencil[e+j-2],cov[k])/(2*h)

proc fv_center_planar*(symbols: RealBuf; indices: IdxBuf; entries, rows, size, actions: int;
    half, cosine, norm, free, inverse: RealBuf; gauge, wilson: int; observables: IdxBuf;
    nobs: int; metric, damping: RealBuf; copies: float64; output, scratch: RealBuf): cint =
  template run(n: static[int]) =
    planar[n](symbols,indices,entries,rows,actions,half,cosine,norm,free,inverse,
              gauge,wilson,observables,nobs,metric,damping,copies,output,scratch)
  case size
  of 4: run(4)
  of 8: run(8)
  of 12: run(12)
  else: return 1

when defined(gfrgHip):
  proc centerPlanarDevice(symbols: RealBuf; indices: IdxBuf; entries, rows, size, actions: int;
      half, cosine, norm, free, inverse: RealBuf; gauge, wilson: int; observables: IdxBuf;
      nobs: int; metric, damping: RealBuf; copies: float64; output: RealBuf): cint {.importc,cdecl.}

  proc fv_center_planar_gpu*(symbols: RealBuf; indices: IdxBuf; entries, rows, size, actions: int;
      half, cosine, norm, free, inverse: RealBuf; gauge, wilson: int; observables: IdxBuf;
      nobs: int; metric, damping: RealBuf; copies: float64; output: RealBuf): cint =
    centerPlanarDevice(symbols,indices,entries,rows,size,actions,half,cosine,norm,free,
                       inverse,gauge,wilson,observables,nobs,metric,damping,copies,output)

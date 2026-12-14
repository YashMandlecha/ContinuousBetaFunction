## Fourier stencil of the uniform-background loop Hessian. Accumulate
## all two-insertion traces for one action without crossing the ABI per link.
import std/complex

type
  Matrix = array[9, Complex64]
  Matrices = ptr UncheckedArray[Matrix]
  Indices = ptr UncheckedArray[int64]
  D = ptr UncheckedArray[float64]

proc product(dest: var Matrix; a,b: Matrix) {.inline.} =
  for i in 0..<3:
    for k in 0..<3:
      for j in 0..<3: dest[3*i+j] += a[3*i+k]*b[3*k+j]

proc realTrace(a,b: Matrix): float64 {.inline.} =
  for i in 0..<3:
    for j in 0..<3:
      let x = a[3*i+j]
      let y = b[3*j+i]
      result += x.re*y.re-x.im*y.im

proc fv_center_stencil*(links, first, second: Matrices; order, paths, width: int;
                        lengths, oriented, offsets: Indices; weights: D;
                        segments, marked: Matrices; output: D) =
  for path in 0..<paths:
    let count = lengths[path].int
    let factor = -2*weights[path]
    template op(i: int): int = int(oriented[path*width+i])
    template segment(i, length, n: int): untyped = segments[((i*width+length)*order+n)]
    template mark(i, length, n, color: int): untyped = marked[((i*width+length)*order+n)*8+color]
    template target(i,j,n,a,b: int): untyped =
      output[((offsets[(path*width+i)*width+j]*order+n)*32+(op(i) mod 4)*8+a)*32+(op(j) mod 4)*8+b]

    for i in 0..<count:
      for n in 0..<order:
        segment(i,0,n) = default(Matrix)
        if n==0:
          for d in 0..<3: segment(i,0,n)[d*4].re = 1
    for length in 1..<count:
      for i in 0..<count:
        let following = (i+1) mod count
        for n in 0..<order:
          var value: Matrix
          for k in 0..n:
            product(value,links[op(i)*order+k],segment(following,length-1,n-k))
          segment(i,length,n) = value

    for i in 0..<count:
      let following = (i+1) mod count
      for length in 0..count-2:
        for n in 0..<order:
          for a in 0..<8:
            var value: Matrix
            for k in 0..n:
              product(value,first[(op(i)*order+k)*8+a],segment(following,length,n-k))
            mark(i,length,n,a) = value
      for n in 0..<order:
        for a in 0..<8:
          for b in 0..<8:
            var trace: float64
            for k in 0..n:
              trace += realTrace(second[((op(i)*order+k)*8+a)*8+b],segment(following,count-1,n-k))
            target(i,i,n,a,b) += factor*trace

    for i in 0..<count:
      for j in i+1..<count:
        let between = j-i-1
        let rest = count-j+i-1
        for n in 0..<order:
          for a in 0..<8:
            for b in 0..<8:
              var trace: float64
              for k in 0..n: trace += realTrace(mark(i,between,k,a),mark(j,rest,n-k,b))
              let contribution = factor*trace
              target(i,j,n,a,b) += contribution
              target(j,i,n,b,a) += contribution

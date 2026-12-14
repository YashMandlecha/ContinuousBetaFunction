## Inverse periodic Fourier transform used by the Wilson cubic contractions.
## The radix-2 branch visits each butterfly once. Other periods use the
## finite Fourier series, retaining all momenta on rectangular lattices.
import std/[complex, math]
import loop_ordinary_grid

type
  FourierAxis = object
    roots: seq[Complex64]
    bitReverse: seq[int]
  OrdinaryFourier* = object
    shape: MomentumIndex
    axes: array[4, FourierAxis]

proc ordinaryFourier*(shape: MomentumIndex): OrdinaryFourier =
  result.shape = shape
  for axis, n in shape:
    for k in 0..<n:
      let angle = (2*PI/float64(n))*float64(k)
      result.axes[axis].roots.add complex(cos(angle), sin(angle))
    if (n and (n-1)) == 0:
      result.axes[axis].bitReverse.setLen(n)
      for k in 1..<n:
        let previous = result.axes[axis].bitReverse[k shr 1]
        result.axes[axis].bitReverse[k] = (previous shr 1) or ((k and 1)*(n shr 1))

proc inverseFourier*(plan: OrdinaryFourier; field: var openArray[Complex64]) =
  var inner = 1
  for axis in countdown(3,0):
    let n = plan.shape[axis]
    let roots = plan.axes[axis].roots
    let reversed = plan.axes[axis].bitReverse
    let outer = field.len div (inner*n)
    var line = newSeq[Complex64](n)
    for segment in 0..<outer:
      for lane in 0..<inner:
        let start = segment*n*inner+lane
        if reversed.len != 0:
          for k, j in reversed: line[j] = field[start+k*inner]
          var width = 2
          while width <= n:
            let half = width div 2
            let step = n div width
            for offset in countup(0, n-width, width):
              for k in 0..<half:
                let left = line[offset+k]
                let right = line[offset+k+half]*roots[k*step]
                line[offset+k] = left+right
                line[offset+k+half] = left-right
            width *= 2
          for k, value in line: field[start+k*inner] = value/float64(n)
        else:
          for k in 0..<n: line[k] = field[start+k*inner]
          for k in 0..<n:
            var total: Complex64
            for j, value in line: total += value*roots[(j*k) mod n]
            field[start+k*inner] = total/float64(n)
    inner *= n

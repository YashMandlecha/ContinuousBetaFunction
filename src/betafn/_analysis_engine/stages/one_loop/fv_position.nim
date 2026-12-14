## Periodic shifted products for the finite position-space Wilson FFT.
## Each stencil row is (Lorentz line, dx, dy, dz, dt), in site-start phases.
type
  Ints = ptr UncheckedArray[int64]
  Reals = ptr UncheckedArray[float64]

proc fv_position_bubble*(shape: Ints; first, second: Reals; groups: int64;
                         outer, starts, inner: Ints; weights, output: Reals)
 =
  let
    nx = int(shape[0])
    ny = int(shape[1])
    nz = int(shape[2])
    nt = int(shape[3])
    volume = nx*ny*nz*nt
  var
    xShift = newSeq[int](nx)
    yShift = newSeq[int](ny)
    zShift = newSeq[int](nz)
    partial = newSeq[float64](nt)
  template shiftedSpan(row: Ints, slot: int, field: Reals, weight: untyped,
                       destination: untyped) =
    block:
      let
        line = int(row[slot])
        base = line*volume + xShift[row[slot+1]] + yShift[row[slot+2]] + zShift[row[slot+3]]
        delta = int(row[slot+4])
        split = nt-delta
      for t {.inject.} in 0 ..< split:
        destination += weight * field[base+t+delta]
      for t {.inject.} in split ..< nt:
        destination += weight * field[base+t-split]
  for x in 0 ..< nx:
    for i in 0 ..< nx: xShift[i] = ((x+i) mod nx)*ny*nz*nt
    for y in 0 ..< ny:
      for i in 0 ..< ny: yShift[i] = ((y+i) mod ny)*nz*nt
      for z in 0 ..< nz:
        for i in 0 ..< nz: zShift[i] = ((z+i) mod nz)*nt
        let target = ((x*ny+y)*nz+z)*nt
        for t in 0 ..< nt: output[target+t] = 0.0
        for j in 0 ..< int(groups):
          for t in 0 ..< nt: partial[t] = 0.0
          for i in int(starts[j]) ..< int(starts[j+1]):
            shiftedSpan(inner, 5*i, first, weights[i], partial[t])
          shiftedSpan(outer, 5*j, second, partial[t], output[target+t])

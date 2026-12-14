## Mark and contract one ordinary HISQ insertion batch.
include fv_sea_trace_arithmetic

type Reals = ptr UncheckedArray[float64]

proc sampledSeaAmplitudes*(rows: int; half, rates, polarization: Reals;
                           gauge, energy: float64; output: Reals) =
  for row in 0..<rows:
    let h = [half[4*row], half[4*row+1], half[4*row+2], half[4*row+3]]
    let kernel = prepareSeaTrace(h, rates[row], gauge)
    let pi = cast[Reals](addr polarization[16*row])
    output[row] = evaluateSeaTrace(kernel, contractSeaTrace(kernel, pi), energy)

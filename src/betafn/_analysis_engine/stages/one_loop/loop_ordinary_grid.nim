## Folded periodic momentum axes and FP ghost columns for the ordinary sum.
## See docs/research/finite-volume-ordinary-deterministic-2026-11-23.md.
import std/[algorithm, math]
import action_square, fv_tree_local, loop_request

type
  MomentumIndex* = array[4, int]
  AxisValues* = array[4, float64]
  FoldedOrdinaryGrid* = object
    periods*: array[4, cint]
    width: MomentumIndex
    momentum*, half*: array[4, seq[float64]]
    count*, volume*: int
  GhostColumn = object
    values: int
    permutation: MomentumIndex
    copies: float64
  GhostOrdinary* = object
    columns: array[10, GhostColumn]
    values: seq[seq[float64]]
    bound*: float64

proc ptrData*[T](values: openArray[T]): ptr UncheckedArray[T] {.inline.} =
  if values.len != 0: cast[ptr UncheckedArray[T]](unsafeAddr values[0])
  else: nil

proc equalPeriodPermutations*(shape: MomentumIndex): seq[MomentumIndex] =
  var permutation = [0, 1, 2, 3]
  while true:
    var valid = true
    for a, b in permutation:
      if shape[a] != shape[b]: valid = false
    if valid: result.add permutation
    if not nextPermutation(permutation): break

proc foldedOrdinaryGrid*(shape: MomentumIndex): FoldedOrdinaryGrid =
  result.count = 1
  result.volume = 1
  for axis, n in shape:
    if n < 1 or n > int(high(cint)) or result.volume > high(int) div n:
      raise newException(LoopNumericalError, "invalid ordinary lattice extent")
    let width = n div 2+1
    if result.count > int(high(cint)) div width:
      raise newException(LoopNumericalError, "folded ordinary grid exceeds native index range")
    result.periods[axis] = cint(n)
    result.width[axis] = width
    result.count *= width
    result.volume *= n
    for k in 0..<width:
      let p = (2*PI/float64(n))*float64(k)
      result.momentum[axis].add p
      result.half[axis].add 2*sin(p/2)
  if result.volume <= 1:
    raise newException(LoopNumericalError, "ordinary sum requires nonzero lattice modes")

func reflectionCount(grid: FoldedOrdinaryGrid; mode: MomentumIndex): int =
  result = 1
  for axis, k in mode:
    if k != 0 and 2*k != int(grid.periods[axis]):
      result *= 2

iterator ordinaryModes*(grid: FoldedOrdinaryGrid): tuple[mode: MomentumIndex, weight: int] =
  var previous, group: MomentumIndex
  for a in 0..3:
    previous[a] = -1
    group[a] = a
    for b in 0..<a:
      if grid.periods[a] == grid.periods[b]:
        previous[a] = b
        group[a] = group[b]
  var mode: MomentumIndex
  var axis = 3
  while axis >= 0:
    inc mode[axis]
    if mode[axis] == grid.width[axis]:
      dec axis
      continue
    while axis < 3:
      inc axis
      mode[axis] = if previous[axis] < 0: 0 else: mode[previous[axis]]
    var counts, repeated: MomentumIndex
    var weight = grid.reflectionCount(mode)
    for a in 0..3:
      inc counts[group[a]]
      weight *= counts[group[a]]
      repeated[a] = 1
      if previous[a] >= 0 and mode[a] == mode[previous[a]]:
        repeated[a] += repeated[previous[a]]
    for a in 0..3: weight = weight div repeated[a]
    yield (mode, weight)

func address(grid: FoldedOrdinaryGrid; mode: MomentumIndex; axes: MomentumIndex): int =
  for a, b in axes: result = result*grid.width[a]+mode[b]

proc ghostColumns*(grid: FoldedOrdinaryGrid): GhostOrdinary =
  var shape = grid.periods
  var green, work, position = newSeq[float64](grid.count)
  var linear = 1
  for a in 0..<grid.width[0]:
    for b in 0..<grid.width[1]:
      for c in 0..<grid.width[2]:
        for d in (if a == 0 and b == 0 and c == 0: 1 else: 0)..<grid.width[3]:
          var rate = 0.0
          for axis, k in [a,b,c,d]: rate += grid.half[axis][k]^2
          green[linear] = 1/rate
          inc linear
  fv_gg_fourier_cpu(addr shape, 0, 0, 0, ptrData(green), ptrData(work), ptrData(green))

  var pairs: array[10, tuple[a, b: int]]
  var masses: array[10, float64]
  var column = 0
  for a in 0..3:
    for b in a..3:
      pairs[column] = (a, b)
      let copies = if a == b: 1.0 else: 2.0
      var representative = column
      for c in 0..<column:
        let (i, j) = pairs[c]
        if (a == b) == (i == j) and shape[i] == shape[a] and shape[j] == shape[b]:
          representative = c
          break
      var permutation = [0, 1, 2, 3]
      if representative == column:
        var maps: seq[cint]
        for axis, period in shape:
          let ma = ord(axis == a)
          let mb = ord(axis == b)
          let marks = ma+mb
          for k in 0..<grid.width[axis]:
            let site = k - marks div 2
            for shift in [0, mb, ma, marks]:
              let x = (site+shift+int(period)) mod int(period)
              maps.add cint(min(x, int(period)-x))
            let count = if marks == 1 and k >= int(period) div 2: 0
                        elif (2*k+marks mod 2) mod int(period) == 0: 1 else: 2
            maps.add cint(count)
        fv_ghost_position(grid.width[0].cint, grid.width[1].cint, grid.width[2].cint,
                          grid.width[3].cint, ptrData(maps), ptrData(green), ptrData(position))
        for value in position: masses[column] += abs(value)
        result.columns[column].values = result.values.len
        result.values.add newSeq[float64](grid.count)
        fv_gg_fourier_cpu(addr shape, a.cint, b.cint, 1, ptrData(position), ptrData(work),
                          ptrData(result.values[^1]))
      else:
        let (i, j) = pairs[representative]
        permutation[i] = a
        permutation[j] = b
        var occupied: array[4, bool]
        occupied[a] = true
        occupied[b] = true
        for source in 0..3:
          if source == i or source == j: continue
          for target in 0..3:
            if shape[target] == shape[source] and not occupied[target]:
              permutation[source] = target
              occupied[target] = true
              break
        masses[column] = masses[representative]
        result.columns[column].values = result.columns[representative].values
      result.bound += copies*masses[column]
      result.columns[column].copies = copies
      result.columns[column].permutation = permutation
      inc column

proc ghostRow*(ghost: GhostOrdinary; grid: FoldedOrdinaryGrid; mode: MomentumIndex;
               destination: var openArray[float64]) =
  let scale = float64(grid.volume)/float64(grid.reflectionCount(mode))
  for i, column in ghost.columns:
    let linear = grid.address(mode, column.permutation)
    destination[i] = scale*column.copies*ghost.values[column.values][linear]

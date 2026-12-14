## Request-local planar Wilson background from the Taylor stencils and
## sector reduction in B/GENERAL_CENTER_MATRIX_REDUCTION_2026-11-23.md.
import std/[algorithm, complex, math]
import center_planar, loop_center_stencils, loop_request
import loop_center_evolution, loop_center_inverse, loop_center_mean, loop_tree
when defined(gfrgHip):
  import loop_center_rectangular_gpu

type
  Reals = ptr UncheckedArray[float64]
  Indices = ptr UncheckedArray[int64]
  ComplexBuffer = ptr UncheckedArray[Complex64]
  Points = ptr UncheckedArray[array[4, float64]]
  Action = tuple[coefficient: float64, clover: bool]
  Plan = object
    stencils: PlanarStencils
    actions: seq[Action]
    singleAxis: bool

template doubles(values: untyped): Reals = cast[Reals](unsafeAddr values[0])
template complexes(values: untyped): ComplexBuffer = cast[ComplexBuffer](unsafeAddr values[0])

template status(error: cstring; capacity: cint; body: untyped) =
  try:
    body
    result = 0
  except CatchableError as exc:
    if error != nil and capacity > 0:
      let buffer = cast[ptr UncheckedArray[char]](error)
      let length = min(exc.msg.len, int(capacity)-1)
      for i in 0..<length: buffer[i] = exc.msg[i]
      buffer[length] = '\0'
    result = 1

proc newPlan(weights: Reals; clover: Indices; count: cint; destination: ptr pointer;
             traces: Reals; singleAxis: bool) =
  if count < 1 or clover[0] != 0 or not (weights[0] < 1.0/8 and weights[0] > -Inf):
    raise newException(LoopNumericalError, "invalid center gauge action")
  var plan = Plan(singleAxis: singleAxis)
  for i in 0..<int(count):
    if not (weights[i] > -Inf and weights[i] < Inf):
      raise newException(LoopNumericalError, "invalid center loop coefficient")
    plan.actions.add (weights[i], clover[i] != 0)
  plan.stencils = buildPlanarStencils(plan.actions,singleAxis)
  traces[0] = plan.stencils.trace4
  traces[1] = plan.stencils.trace22
  let context = createShared(Plan)
  context[] = move(plan)
  destination[] = context

proc fv_loop_planar_center_new*(weights: Reals; clover: Indices; count: cint;
    destination: ptr pointer; traces: Reals; error: cstring; capacity: cint): cint
 =
  status(error, capacity): newPlan(weights,clover,count,destination,traces,false)

proc fv_loop_axis_center_new*(weights: Reals; clover: Indices; count: cint;
    destination: ptr pointer; traces: Reals; error: cstring; capacity: cint): cint
 =
  status(error, capacity): newPlan(weights,clover,count,destination,traces,true)

proc fv_loop_planar_center_free*(context: pointer) =
  if context != nil:
    reset(cast[ptr Plan](context)[])
    deallocShared(context)

proc prepare(plan: Plan; points: openArray[array[4, float64]]; count: int;
             half, cosine, norm, free, inverse: var seq[float64]; output: Reals) =
  let actions = plan.actions.len
  let gauge = plan.actions[0].coefficient
  for row, point in points:
    var h, c, h2, diagonal, weighted, sine: array[4, float64]
    var rate, fourth, sineRate: float64
    for i, q in point:
      h[i] = 2*sin(q/2)
      c[i] = cos(q/2)
      h2[i] = h[i]*h[i]
      sine[i] = sin(q)
      rate += h2[i]
      fourth += h2[i]*h2[i]
      sineRate += sine[i]*sine[i]
      half[4*row+i] = h[i]
      cosine[4*row+i] = c[i]
    if not (rate > 0 and rate < Inf):
      raise newException(LoopNumericalError, "invalid primed planar momentum")
    norm[row] = rate
    let mean = fourth/rate
    var normalizer = 0.0
    for i in 0..3:
      diagonal[i] = 1/(1-gauge*(h2[i]+mean))
      weighted[i] = diagonal[i]*h2[i]
      normalizer += weighted[i]
    for i in 0..3:
      for j in 0..3:
        let index = 16*row+4*i+j
        # Use the other three directions for the diagonal so the
        # longitudinal inverse is exactly zero on a momentum axis.
        let others = weighted[(i+3) mod 4]+weighted[(i+2) mod 4]+weighted[(i+1) mod 4]
        let entry = if i == j: diagonal[i]*others else: -(diagonal[i]*h[i])*(diagonal[j]*h[j])
        inverse[index] = entry/(normalizer*rate)
        for a, action in plan.actions:
          let k = (row*actions+a)*16+4*i+j
          if action.clover:
            let kernel = -sine[i]*sine[j]+(if i == j: sineRate else: 0.0)
            free[k] = kernel*c[i]*c[j]
          else:
            let coefficient = action.coefficient
            let kernel = -h[i]*h[j]*(1-coefficient*(h2[i]+h2[j]))
            free[k] = kernel+(if i == j: rate-coefficient*fourth-coefficient*h2[i]*rate else: 0.0)

    if output != nil:
      let a = (h[0]*c[0]/rate)^2
      let b = (h[1]*c[1]/rate)^2
      let u = h2[0]/rate
      let v = h2[1]/rate
      let offset = row*(3+5*count)
      for i in 0..<(3+5*count): output[offset+i] = 0.0
      output[offset] = rate
      output[offset+1] = plan.stencils.trace4*((u+v)/720+(u*u+v*v)/288+(a*u+b*v)/12+(a+b)^2/4)
      output[offset+1] += plan.stencils.trace22*(u*v/144+(a*v+b*u)/12)

proc fv_loop_planar_center*(context: pointer; points: Points; rows: int64;
    wilson: cint; observables: Indices; count, gpu: cint; output: Reals;
    error: cstring; capacity: cint): cint =
  status(error, capacity):
    let plan = cast[ptr Plan](context)
    let actions = plan.actions.len
    if plan.singleAxis or wilson < 0 or int(wilson) >= actions or count < 1 or rows < 0:
      raise newException(LoopNumericalError, "invalid planar Wilson channels")
    for i in 0..<int(count):
      if observables[i] < 0 or observables[i] >= int64(actions):
        raise newException(LoopNumericalError, "invalid planar Wilson observable")
    const blockRows = 768
    for start in countup(0, int(rows)-1, blockRows):
      let blockSize = min(int(rows)-start, blockRows)
      template blockPoints: untyped = points.toOpenArray(start, start+blockSize-1)
      let destination = cast[Reals](addr output[start*(3+5*int(count))])
      var half = newSeq[float64](blockSize*4)
      var cosine = newSeq[float64](blockSize*4)
      var norm = newSeq[float64](blockSize)
      var inverse = newSeq[float64](blockSize*16)
      var free = newSeq[float64](blockSize*actions*16)
      prepare(plan[], blockPoints, int(count), half, cosine, norm, free, inverse, destination)
      for sector in plan.stencils.sectors:
        let size = 4*sector.colors
        let symbols = sectorSymbols(sector, blockPoints)
        let marks = if symbols.len == 0: nil else: doubles(symbols)
        let indices = if sector.indices.len == 0: nil else: cast[Indices](unsafeAddr sector.indices[0])
        when defined(gfrgHip):
          if gpu != 0 and blockSize >= 384 and size >= 8 and (5*actions+22)*size*size*8 <= 48*1024:
            if fv_center_planar_gpu(marks, indices, sector.indices.len, blockSize, size, actions,
                doubles(half), doubles(cosine), doubles(norm), doubles(free), doubles(inverse), 0,
                int(wilson), observables, int(count), doubles(sector.metric), doubles(sector.damping),
                float64(sector.copies), destination) != 0:
              raise newException(LoopNumericalError, "planar Wilson device contraction failed")
            continue
        var scratch = newSeq[float64](5*actions*size*size)
        if fv_center_planar(marks, indices, sector.indices.len, blockSize, size, actions, doubles(half),
            doubles(cosine), doubles(norm), doubles(free), doubles(inverse), 0, int(wilson),
            observables, int(count), doubles(sector.metric), doubles(sector.damping),
            float64(sector.copies), destination, doubles(scratch)) != 0:
          raise newException(LoopNumericalError, "planar Wilson contraction failed")

proc sectorKernel(sector: RealSector; symbols, free: openArray[float64];
                  count, actions, action, grades: int): seq[Complex64] =
  let colors = sector.colors
  let size = 4*colors
  let cells = size*size
  let width = count*cells
  let terms = sector.indices.len
  result = newSeq[Complex64](grades*width)
  for row in 0..<count:
    let base = row*cells
    for a in 0..3:
      for b in 0..3:
        let value = free[(row*actions+action)*16+4*a+b]
        for c in 0..<colors: result[base+(a*colors+c)*size+b*colors+c].re = value
    for j, index in sector.indices:
      let (channel, grade) = (int(index[0]) div 5,int(index[0]) mod 5)
      if channel != action or grade >= grades: continue
      let i = int(index[1])
      let k = int(index[2])
      let value = symbols[row*terms+j]
      result[grade*width+base+i*size+k].re = value
      result[grade*width+base+k*size+i].re = value

proc rectangularPlanar*(context: pointer; points: Points;
    weights,times: Reals; rows,nt,flow,observable,degree: cint; logWeight: ptr float64;
    output: Reals; error: cstring; capacity: cint; useGpu: bool): cint =
  status(error, capacity):
    let plan = cast[ptr Plan](context)
    let actions = plan.actions.len
    if plan.singleAxis or rows < 1 or rows > 32 or nt < 1 or degree < 1 or
        flow < 0 or int(flow) >= actions or observable < 0 or int(observable) >= actions:
      raise newException(LoopNumericalError, "invalid rectangular planar center block")
    let count = int(rows)
    var half, cosine = newSeq[float64](count*4)
    var norm = newSeq[float64](count)
    var inverse = newSeq[float64](count*16)
    var free = newSeq[float64](count*actions*16)
    var ghost = newSeq[float64](3*count)
    template samples: untyped = points.toOpenArray(0,count-1)
    prepare(plan[],samples,0,half,cosine,norm,free,inverse,doubles(ghost))
    logWeight[] = 0
    for row in 0..<count: logWeight[] += weights[row]*ghost[3*row+1]
    for i in 0..<int(nt): output[i] = 0
    var part = newSeq[float64](int(nt))
    var logRows = newSeq[float64](count)
    let selected = [4.cint]
    for sector in plan.stencils.sectors:
      let colors = sector.colors
      let size = 4*colors
      let cells = size*size
      let width = count*cells
      let symbols = sectorSymbols(sector,samples)
      let gaugeKernel = sectorKernel(sector,symbols,free,count,actions,0,5)
      let flowKernel = sectorKernel(sector,symbols,free,count,actions,int(flow),5)
      let energy = sectorKernel(sector,symbols,free,count,actions,int(observable),5)
      var constant, linear, energyShift, covariance = newSeq[Complex64](5*width)
      if fv_center_transverse_inverse(rows,cint(colors),5,cast[Reals](points),
          complexes(gaugeKernel),complexes(covariance),doubles(logRows)) != 0:
        raise newException(LoopNumericalError, "singular rectangular center covariance")
      for row in 0..<count:
        logWeight[] += float64(sector.copies)*weights[row]*logRows[row]
      var maxRate = 0.0
      for row in 0..<count:
        let base = row*cells
        for i in 0..<size:
          var rate = 0.0
          for j in 0..<size:
            let matrixCell = i*size+j
            let pos = base+matrixCell
            rate += abs(flowKernel[pos].re)
            for grade in 0..4:
              let destination = grade*width+pos
              var force = -flowKernel[destination].re
              if grade >= 2:
                for k in 0..<size:
                  force -= sector.metric[i*size+k]*flowKernel[(grade-2)*width+base+k*size+j].re
              # The normalized SU(2) planar drift is -C. At grade
              # 3/4, substituting eps -> eps - t eps^3 gives -K1/-2K2.
              if grade >= 3:
                let multiplicity = float64(grade-2)
                linear[destination].re = multiplicity*flowKernel[(grade-2)*width+pos].re
                energyShift[destination].re = -multiplicity*energy[(grade-2)*width+pos].re
              if grade == 4:
                force -= sector.metric[3*cells+matrixCell]
                for k in 0..<size:
                  let at = i*size+k
                  let source = flowKernel[base+k*size+j].re
                  force -= sector.metric[cells+at]*source
                  linear[destination].re -= sector.metric[2*cells+at]*source
              constant[destination].re = force
          maxRate = max(maxRate,rate)
      let covarianceRows = complexes(covariance)
      let constRows = complexes(constant)
      let linearRows = complexes(linear)
      let energyRows = complexes(energy)
      let changeRows = complexes(energyShift)
      when defined(gfrgHip):
        if useGpu and degree == 24:
          if rectangularDevice(rows,cint(size),nt,1,covarianceRows,constRows,linearRows,
              energyRows,changeRows,times,weights,doubles(part)) != 0:
            raise newException(LoopNumericalError,"rectangular planar device evolution failed")
          for i in 0..<int(nt): output[i] += float64(sector.copies)*part[i]
          continue
      var code: cint
      if times[nt-1]*maxRate > 4*float64(nt):
        code = fv_center_rectangular_heat(rows,cint(size),nt,covarianceRows,constRows,
          linearRows,energyRows,changeRows,times,weights,doubles(part))
      else:
        code = fv_center_evolve(rows,cint(size),5,degree,nt,1,covarianceRows,constRows,
          linearRows,energyRows,changeRows,times,weights,
          cast[ptr UncheckedArray[cint]](unsafeAddr selected[0]),doubles(part))
      if code != 0:
        raise newException(LoopNumericalError, "rectangular center evolution failed")
      for i in 0..<int(nt): output[i] += float64(sector.copies)*part[i]

func rotatedEntry(matrix: openArray[Complex64]; base, colors, a, b: int;
                  vectors: array[4,array[4,float64]]): Complex64 =
  let size = 4*colors
  let c = a mod colors
  let d = b mod colors
  for i in 0..3:
    for j in 0..3:
      result += (vectors[i][a div colors]*vectors[j][b div colors])*
                matrix[base+(i*colors+c)*size+j*colors+d]

proc fv_loop_axis_center_rectangular*(context: pointer; points: Points;
    weights,times: Reals; rows,nt,flow: cint; output: Reals;
    error: cstring; capacity: cint): cint =
  status(error, capacity):
    let plan = cast[ptr Plan](context)
    let actions = plan.actions.len
    if not plan.singleAxis or rows < 1 or rows > 32 or nt < 1 or
        flow < 0 or int(flow) >= actions:
      raise newException(LoopNumericalError, "invalid single-axis center block")
    let count = int(rows)
    var half, cosine = newSeq[float64](count*4)
    var norm = newSeq[float64](count)
    var inverse = newSeq[float64](count*16)
    var free = newSeq[float64](count*actions*16)
    template samples: untyped = points.toOpenArray(0,count-1)
    prepare(plan[],samples,0,half,cosine,norm,free,inverse,nil)
    for i in 0..<int(nt): output[i] = 0
    var part = newSeq[float64](int(nt))
    # The singlet commutes with the single-axis field and has no mark.
    for sectorNumber in 0..1:
      let sector = addr plan.stencils.sectors[sectorNumber]
      let colors = sector.colors
      let size = 4*colors
      let cells = size*size
      let width = count*cells
      let symbols = sectorSymbols(sector[],samples)
      let gaugeKernel = sectorKernel(sector[],symbols,free,count,actions,0,2)
      let flowKernel = sectorKernel(sector[],symbols,free,count,actions,int(flow),3)
      var covariance = newSeq[Complex64](2*width)
      if fv_center_transverse_inverse(rows,cint(colors),2,cast[Reals](points),
          complexes(gaugeKernel),complexes(covariance),nil) != 0:
        raise newException(LoopNumericalError, "singular single-axis center covariance")
      var contact = newSeq[Complex64](width)
      var k1, c0, c1, secondVariation = newSeq[Complex64](width)
      var rates = newSeq[float64](count*size)
      for row in 0..<count:
        let base = row*cells
        let freeCell = (row*actions+int(flow))*16
        var freeFlow: array[4,array[4,float64]]
        for i in 0..3:
          for j in 0..3: freeFlow[i][j] = free[freeCell+4*i+j]
        let eigen = diagonalize(freeFlow)
        for i in 0..<size:
          rates[row*size+i] = eigen.rates[i div colors]
          for j in 0..<size:
            let pos = base+i*size+j
            contact[pos] = 2.0*flowKernel[2*width+pos]
            for k in 0..<size:
              contact[pos] -= (2*sector.metric[i*size+k])*flowKernel[base+k*size+j]
        for i in 0..<size:
          for j in 0..<size:
            let pos = base+i*size+j
            k1[pos] = rotatedEntry(flowKernel,width+base,colors,i,j,eigen.vectors)
            c0[pos] = rotatedEntry(covariance,base,colors,i,j,eigen.vectors)
            c1[pos] = rotatedEntry(covariance,width+base,colors,i,j,eigen.vectors)
            secondVariation[pos] = rotatedEntry(contact,base,colors,i,j,eigen.vectors)
      if fv_center_induced_mean(rows,cint(size),nt,doubles(rates),times,weights,
          complexes(k1),complexes(c0),complexes(c1),complexes(secondVariation),doubles(part)) != 0:
        raise newException(LoopNumericalError, "single-axis center contraction failed")
      for i in 0..<int(nt): output[i] += float64(sector.copies)*part[i]

type
  Momentum = array[4, float64]
  CoordinateWeight = tuple[point: Momentum, weight: float64]

func comparePoints(left, right: Momentum): int =
  for i in 0..3:
    if left[i] != right[i]: return cmp(left[i], right[i])
  0

func foldedPoint(point: Momentum; permutation: array[4, int]; active: int): Momentum =
  for i in 0..3: result[i] = point[permutation[i]]
  for (first, stop) in [(0, active), (active, 4)]:
    for i in first+1..<stop:
      var j = i
      while j > first and result[j] < result[j-1]:
        swap(result[j], result[j-1])
        dec j

proc mergeRule(pointRows: Points; measures: Reals; count: int;
               source: openArray[CoordinateWeight]; measure, stride: int): int =
  var left, right, overlap = 0
  while left < count and right < source.len:
    let comparison = comparePoints(pointRows[left], source[right].point)
    if comparison <= 0: inc left
    if comparison >= 0: inc right
    if comparison == 0: inc overlap
  result = count+source.len-overlap

  # The output already contains the previous classes. Walk backward so
  # every old row is read before a new row could overwrite it.
  left = count-1
  right = source.high
  for row in countdown(result-1, 0):
    let comparison =
      if right < 0: 1
      elif left < 0: -1
      else: comparePoints(pointRows[left], source[right].point)
    let start = row*stride
    if comparison >= 0:
      pointRows[row] = pointRows[left]
      for j in 0..<measure: measures[start+j] = measures[left*stride+j]
      dec left
    else:
      pointRows[row] = source[right].point
      for j in 0..<measure: measures[start+j] = 0
    if comparison <= 0:
      measures[start+measure] = source[right].weight
      dec right
    else:
      measures[start+measure] = 0

proc fv_loop_planar_permute_rule*(points: Points; weights: Reals; rows: int64;
    permutations: Indices; classes, active: cint; outputPoints: Points;
    outputWeights: Reals; outputCount: ptr int64; error: cstring; capacity: cint): cint
 =
  status(error, capacity):
    if classes < 1 or active < 1 or active > 3 or rows < 0 or rows > high(int) div int(classes):
      raise newException(LoopNumericalError, "invalid planar momentum rule layout")
    if rows == 0:
      outputCount[] = 0
      return 0
    var scratch = newSeq[CoordinateWeight](int(rows))
    var count = 0
    for m in 0..<int(classes):
      var permutation: array[4, int]
      var used: set[0..3]
      for i in 0..3:
        let p = permutations[4*m+i]
        if p < 0 or p > 3 or int(p) in used:
          raise newException(LoopNumericalError, "invalid planar momentum permutation")
        used.incl int(p)
        permutation[i] = int(p)
      for i in 0..<int(rows):
        scratch[i] = (foldedPoint(points[i], permutation, int(active)), weights[i])
      # Preserve the original row order for weights sharing one coordinate.
      scratch.sort(proc (left, right: CoordinateWeight): int = comparePoints(left.point, right.point))
      var occupied = 0
      for i in 0..<int(rows):
        if occupied > 0 and scratch[i].point == scratch[occupied-1].point:
          scratch[occupied-1].weight += scratch[i].weight
        else:
          scratch[occupied] = scratch[i]
          inc occupied
      count = mergeRule(outputPoints, outputWeights, count,
                        scratch.toOpenArray(0, occupied-1), m, int(classes))
    outputCount[] = int64(count)

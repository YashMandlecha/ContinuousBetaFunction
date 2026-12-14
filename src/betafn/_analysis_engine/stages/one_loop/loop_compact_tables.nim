## Chebyshev tables of the one-root gauge factor and energy insertion.
##
## The determinant and the centered energy trace of one root are sums over
## all lattice momenta, shifted by the root. The zero momentum term is singular
## at vanishing root and is kept in closed form. The remaining terms are smooth and
## even in each component of the root over the whole root cell, so a tensor
## Chebyshev series in the squared components represents them. The series is
## built in memory for one request from the direct evaluator and is never stored.
## Extents that are equal give equal values under exchange of their axes, and the
## build uses that.
import std/[algorithm, math]
import compact, loop_request, loop_compact_fields, loop_workers

type
  Reals = ptr UncheckedArray[float64]
  RootTable* = object
    ## Coefficients are stored as [m0][m1][m2][m3][column].
    active*: bool
    order*, columns*, rank*, terms*: int
    half: CompactVector          ## half periods of the root cell
    coefficients: seq[float64]   ## dense coefficients before reduction
    index: seq[array[4,int32]]   ## kept multi-indices
    reduced: seq[float64]        ## terms x rank
    basis: seq[float64]          ## rank x columns
    errors*: seq[float64]        ## largest observed deviation per observable, not a bound
  CompactTables* = object
    log*, trace*: RootTable
    gauge: CompactGauge
    unmatched: seq[int]

proc expm1(x: float64): float64 {.importc, header: "<math.h>".}

proc nearModes(g: CompactGauge): seq[CompactVector] =
  ## Zero momentum and its nearest neighbors. Their terms are singular nearest to the
  ## root cell, so they stay in closed form.
  result.add default(CompactVector)
  for a,n in g.compactRequest.extents:
    for sign in [1.0,-1.0]:
      if sign < 0 and n == 2: continue  # both signs are the same mode
      var p: CompactVector
      p[a] = sign*2*PI/float64(n)
      result.add p

proc softParts(g: CompactGauge; points: openArray[CompactVector]; insertion: bool):
    tuple[log, trace: seq[float64]] =
  ## Closed-form terms of the near modes, for log(|root|^4 Q) and for the unmatched
  ## traces (unmatched observables times ages per root).
  let request = g.compactRequest
  let count = points.len
  let nt = request.times.len
  let unmatched = g.unmatchedOperators
  let width = unmatched.len
  var shifts = newSeq[CompactVector](count)
  for row,v in points:
    let short = shortRoot(v,g.period)
    for a in 0..3: shifts[row][a] = short[a]/g.ell
  result.log = newSeq[float64](count)
  if insertion: result.trace = newSeq[float64](count*width*nt)
  let (factors,quartic) = g.unmatchedWeights
  var symbols = newSeq[float64](3*count)
  var marks = newSeq[float64](max(1,count*width))
  var rates = newSeq[float64](count)
  var momenta = newSeq[CompactVector](count)
  for mode in nearModes(g):
    for row in 0..<count:
      for a in 0..3: momenta[row][a] = shifts[row][a]+mode[a]
    if fv_compact_diagonal_symbols(count.cint,0,0,cast[Reals](unsafeAddr momenta[0]),
        cast[Reals](unsafeAddr symbols[0]),request.gaugeC1,request.gaugeC1) != 0:
      raise newException(LoopNumericalError,"root table touches an exact zero root")
    for row in 0..<count: result.log[row] += symbols[3*row]
    if not insertion or width == 0: continue
    if fv_compact_soft_amplitudes(count.cint,width.cint,
        cint(1.0/16 in quartic),cast[Reals](unsafeAddr momenta[0]),
        cast[Reals](unsafeAddr factors[0]),cast[Reals](unsafeAddr quartic[0]),
        cast[Reals](unsafeAddr marks[0]),
        cast[Reals](unsafeAddr rates[0]),request.gaugeC1) != 0:
      raise newException(LoopNumericalError,"root table soft trace failed")
    for row in 0..<count:
      for it,age in request.times:
        let x = -2*age*rates[row]
        let decay = exp(x)
        let common = 3*expm1(x)
        for j in 0..<width:
          result.trace[(row*width+j)*nt+it] += marks[row*width+j]*decay+common
  # The weight carries the length of the root as given, also outside the cell.
  for row,v in points: result.log[row] += 2*ln(radius2(v))-4*ln(g.ell)

proc smoothRows(g: CompactGauge; points: openArray[CompactVector]; insertion: bool):
    tuple[values: seq[float64], logError, traceError: seq[float64]] =
  ## Directly evaluated smooth parts. The log part has one column, the
  ## insertion has observables times ages columns.
  let request = g.compactRequest
  let nt = request.times.len
  let ops = request.observables.len
  let direct = evaluateGauge(g,points,insertion)
  let soft = softParts(g,points,insertion)
  if not insertion:
    result.values = newSeq[float64](points.len)
    for row in 0..<points.len: result.values[row] = ln(direct.normalized[row])-soft.log[row]
    result.logError = direct.logError
    return
  result.values = direct.trace
  result.traceError = direct.traceError
  let width = g.unmatchedOperators.len
  for j,op in g.unmatchedOperators:
    for row in 0..<points.len:
      for it in 0..<nt:
        result.values[(row*ops+op)*nt+it] -= soft.trace[(row*width+j)*nt+it]

proc cpuGauge(g: CompactGauge): CompactGauge =
  ## The same request evaluated on the CPU. The table build runs on worker threads,
  ## where one device call per node would contend.
  result = g
  var request = g.compactRequest
  request.useGpu = false
  result.setCompactRequest(request)

proc reduceTable(t: var RootTable; dropBudget: float64) =
  ## Rank reduction of the columns by one-sided Jacobi rotations and removal of
  ## the smallest terms within a bounded budget.
  let n = t.order
  let total = n*n*n*n
  let cols = t.columns
  var rotation = newSeq[float64](cols*cols)
  for c in 0..<cols: rotation[c*cols+c] = 1
  var a = t.coefficients           # total x cols
  if cols > 1:
    # The rotations act on the triangular factor of the columns. They diagonalize the
    # Gram matrix of the full columns without touching the long columns again.
    var column = newSeq[seq[float64]](cols)
    for c in 0..<cols:
      column[c] = newSeq[float64](total)
      for k in 0..<total: column[c][k] = a[k*cols+c]
    var r = newSeq[float64](cols*cols)
    for j in 0..<cols:
      for pass in 0..1:
        for k in 0..<j:
          var dot = 0.0
          for x in 0..<total: dot += column[k][x]*column[j][x]
          r[k*cols+j] += dot
          for x in 0..<total: column[j][x] -= dot*column[k][x]
      var norm = 0.0
      for x in 0..<total: norm += column[j][x]*column[j][x]
      norm = sqrt(norm)
      r[j*cols+j] = norm
      if norm > 0:
        for x in 0..<total: column[j][x] /= norm
    for sweep in 0..<40:
      var changed = false
      for p in 0..<cols-1:
        for q in p+1..<cols:
          var alpha, beta, gamma = 0.0
          for k in 0..<cols:
            let x = r[k*cols+p]
            let y = r[k*cols+q]
            alpha += x*x
            beta += y*y
            gamma += x*y
          if gamma == 0 or abs(gamma) <= 1e-15*sqrt(alpha*beta): continue
          changed = true
          let zeta = (beta-alpha)/(2*gamma)
          let tangent = (if zeta >= 0: 1.0 else: -1.0)/(abs(zeta)+sqrt(1+zeta*zeta))
          let cosine = 1/sqrt(1+tangent*tangent)
          let sine = cosine*tangent
          for k in 0..<cols:
            let x = r[k*cols+p]
            let y = r[k*cols+q]
            r[k*cols+p] = cosine*x-sine*y
            r[k*cols+q] = sine*x+cosine*y
            let u = rotation[k*cols+p]
            let v = rotation[k*cols+q]
            rotation[k*cols+p] = cosine*u-sine*v
            rotation[k*cols+q] = sine*u+cosine*v
      if not changed: break
    var rotated = newSeq[float64](total*cols)
    for k in 0..<total:
      for q in 0..<cols:
        var value = 0.0
        for p in 0..<cols: value += a[k*cols+p]*rotation[p*cols+q]
        rotated[k*cols+q] = value
    a = rotated
  var norms = newSeq[float64](cols)
  var largest = 0.0
  for c in 0..<cols:
    for k in 0..<total: norms[c] += a[k*cols+c]*a[k*cols+c]
    norms[c] = sqrt(norms[c])
    largest = max(largest,norms[c])
  var kept: seq[int]
  for c in 0..<cols:
    if norms[c] > 1e-11*largest or cols == 1: kept.add c
  t.rank = kept.len
  # a = reduced factors: values(theta, col) = sum_r R[theta][r] * V[r][col] with a = A*rotation.
  t.basis = newSeq[float64](t.rank*cols)
  for r,c in kept:
    for col in 0..<cols: t.basis[r*cols+col] = rotation[col*cols+c]
  # Drop the smallest terms while the sum of their largest column values stays below
  # the drop budget. Chebyshev polynomials are bounded by one, so that sum bounds the
  # change of every column at every root.
  var size = newSeq[float64](total)
  var order = newSeq[int](total)
  for k in 0..<total:
    order[k] = k
    for c in 0..<cols: size[k] = max(size[k],abs(t.coefficients[k*cols+c]))
  order.sort(proc(x,y: int): int = cmp(size[x],size[y]))
  var dropped = newSeq[bool](total)
  var spent = 0.0
  for k in order:
    if spent+size[k] > dropBudget: break
    spent += size[k]
    dropped[k] = true
  for k in 0..<total:
    if dropped[k]: continue
    var m = k
    var idx: array[4,int32]
    for axis in countdown(3,0):
      idx[axis] = int32(m mod n)
      m = m div n
    t.index.add idx
    for c in kept: t.reduced.add a[k*cols+c]
  t.terms = t.index.len
  t.coefficients.setLen(0)

proc buildTable(g: CompactGauge; order, columns: int; insertion: bool; workers: int;
                target: float64): RootTable =
  let request = g.compactRequest
  result.order = order
  result.columns = columns
  for a in 0..3: result.half[a] = g.period[a]/2
  # Nodes in X = 2 y^2 - 1 with y the root component in half periods.
  var nodes = newSeq[float64](order)
  for j in 0..<order: nodes[j] = sqrt((1+cos(PI*(2*float64(j)+1)/(2*float64(order))))/2)
  # Axes with equal extents share an orbit. Only sorted representatives are evaluated.
  var group: array[4,int]
  for a in 0..3:
    group[a] = a
    for b in 0..<a:
      if request.extents[b] == request.extents[a]: group[a] = group[b]
  var canonical: seq[array[4,int]]
  var lookup = newSeq[int](order*order*order*order)
  for k in lookup.mitems: k = -1
  for code in 0..<lookup.len:
    var index: array[4,int]
    var rest = code
    for a in countdown(3,0):
      index[a] = rest mod order
      rest = rest div order
    var sorted = index
    for a in 0..3:
      for b in a+1..3:
        if group[a] == group[b] and sorted[b] < sorted[a]: swap(sorted[a],sorted[b])
    let key = ((sorted[0]*order+sorted[1])*order+sorted[2])*order+sorted[3]
    if lookup[key] < 0:
      lookup[key] = canonical.len
      canonical.add sorted
    lookup[code] = lookup[key]
  # The group swap above keeps the first representative of each orbit. Resolve
  # every node to it before the values are filled.
  var orbitValues = newSeq[seq[float64]](canonical.len)
  let batch = 16
  let jobs = (canonical.len+batch-1) div batch
  let cpu = cpuGauge(g)
  let shared = unsafeAddr cpu
  orderedJobs(jobs,workers,proc (job: int) =
    let first = job*batch
    let last = min(first+batch,canonical.len)
    var points = newSeq[CompactVector](last-first)
    for i in first..<last:
      for a in 0..3: points[i-first][a] = nodes[canonical[i][a]]*shared[].period[a]/2
    let rows = smoothRows(shared[],points,insertion)
    for i in first..<last:
      orbitValues[i] = rows.values[(i-first)*columns..<(i-first+1)*columns])
  # Tensor transform to even Chebyshev coefficients, one axis at a time.
  let n = order
  var values = newSeq[float64](lookup.len*columns)
  for code in 0..<lookup.len:
    for c in 0..<columns: values[code*columns+c] = orbitValues[lookup[code]][c]
  var matrix = newSeq[float64](n*n)
  for m in 0..<n:
    for j in 0..<n:
      matrix[m*n+j] = (if m == 0: 1.0 else: 2.0)/float64(n)*cos(PI*float64(m)*(2*float64(j)+1)/(2*float64(n)))
  for axis in 0..3:
    let stride = columns*n^(3-axis)
    let blocks = lookup.len*columns div (stride*n)
    var next = newSeq[float64](values.len)
    for b in 0..<blocks:
      for m in 0..<n:
        for j in 0..<n:
          let w = matrix[m*n+j]
          for s in 0..<stride:
            next[(b*n+m)*stride+s] += w*values[(b*n+j)*stride+s]
    values = next
  result.coefficients = values
  result.reduceTable(target/4)
  result.active = true

proc evaluateTable*(t: RootTable; point: CompactVector; period: CompactVector;
                    output: var openArray[float64]) =
  ## Sum the kept terms of the series at one root. `output` receives `t.columns` values.
  let n = t.order
  let rank = t.rank
  let cols = t.columns
  var basis: array[4,array[64,float64]]
  for a in 0..3:
    let y = point[a]/t.half[a]
    let x = min(1.0,max(-1.0,2*y*y-1))
    basis[a][0] = 1
    if n > 1: basis[a][1] = x
    for m in 2..<n: basis[a][m] = 2*x*basis[a][m-1]-basis[a][m-2]
  var reduced: array[128,float64]
  if rank > 128: raise newException(LoopNumericalError,"root table rank exceeds its buffer")
  for r in 0..<rank: reduced[r] = 0
  let values = cast[Reals](unsafeAddr t.reduced[0])
  for k in 0..<t.terms:
    let i = t.index[k]
    let product = basis[0][i[0]]*basis[1][i[1]]*basis[2][i[2]]*basis[3][i[3]]
    let at = k*rank
    for r in 0..<rank: reduced[r] += product*values[at+r]
  for c in 0..<cols: output[c] = 0
  for r in 0..<rank:
    let w = reduced[r]
    for c in 0..<cols: output[c] += w*t.basis[r*cols+c]

const checkCount = 256

proc checkPoints(g: CompactGauge): seq[CompactVector] =
  ## Half the points are uniform in the root cell. A quarter sit near its corners and
  ## a quarter are small roots, where the radial subtraction magnifies errors.
  var state = 0x9E3779B97F4A7C15'u64
  result = newSeq[CompactVector](checkCount)
  for i,v in result.mpairs:
    for a in 0..3:
      state = state*6364136223846793005'u64+1442695040888963407'u64
      let u = float64(state shr 11)/float64(1'u64 shl 53)-0.5
      let fraction =
        if i < checkCount div 2: u
        elif i < 3*checkCount div 4: (if u < 0: -0.5-0.1*u else: 0.5-0.1*u)
        else: 0.2*u
      v[a] = fraction*g.period[a]

proc checkRows(g: CompactGauge; points: seq[CompactVector]; insertion: bool;
               columns, workers: int): seq[float64] =
  ## Directly evaluated smooth parts at the check points.
  var rows = newSeq[float64](points.len*columns)
  let output = addr rows
  let list = unsafeAddr points
  let cpu = cpuGauge(g)
  let shared = unsafeAddr cpu
  const batch = 8
  orderedJobs((points.len+batch-1) div batch,workers,proc (job: int) =
    let first = job*batch
    let last = min(first+batch,list[].len)
    let part = smoothRows(shared[],list[][first..<last],insertion)
    for i in 0..<part.values.len: output[][first*columns+i] = part.values[i])
  rows

proc verify(t: var RootTable; g: CompactGauge; points: seq[CompactVector]; direct: seq[float64];
            ops: int) =
  ## Largest deviation from the direct evaluator at the check points, per observable.
  ## It is an observed deviation. It does not bound the error elsewhere.
  let nt = t.columns div ops
  t.errors = newSeq[float64](ops)
  var columns = newSeq[float64](t.columns)
  for row,v in points:
    evaluateTable(t,v,g.period,columns)
    for c in 0..<t.columns:
      let op = c div nt
      t.errors[op] = max(t.errors[op],abs(columns[c]-direct[row*t.columns+c]))

proc tableNodes*(g: CompactGauge; order: int): int =
  ## Number of direct evaluations that a table of this order needs.
  var seen: array[4,bool]
  result = 1
  for a in 0..3:
    if seen[a]: continue
    var width = 0
    for b in a..3:
      if g.compactRequest.extents[b] == g.compactRequest.extents[a]:
        seen[b] = true
        inc width
    var count = 1
    for j in 0..<width: count = count*(order+j) div (j+1)
    result *= count

proc buildLogTable*(tables: var CompactTables; g: CompactGauge; workers: int; target: float64) =
  ## The order grows until the observed deviation from the direct evaluator
  ## reaches its target, or the cap is reached.
  tables.gauge = g
  let points = checkPoints(g)
  let rows = checkRows(g,points,false,1,workers)
  for order in countup(12,24,4):
    tables.log = buildTable(g,order,1,false,workers,target)
    verify(tables.log,g,points,rows,1)
    if tables.log.errors[0] < target: break

proc buildTraceTable*(tables: var CompactTables; g: CompactGauge; workers: int; target: float64) =
  tables.gauge = g
  let ops = g.compactRequest.observables.len
  let columns = ops*g.compactRequest.times.len
  let points = checkPoints(g)
  let rows = checkRows(g,points,true,columns,workers)
  for order in countup(8,20,4):
    tables.trace = buildTable(g,order,columns,true,workers,target)
    verify(tables.trace,g,points,rows,ops)
    if max(tables.trace.errors) < target: break

proc tableRows*(t: CompactTables; points: openArray[CompactVector]; insertion: bool): GaugeRows =
  ## The table counterpart of evaluateGauge for the same roots.
  let g = t.gauge
  let request = g.compactRequest
  let nt = request.times.len
  let ops = request.observables.len
  let soft = softParts(g,points,insertion)
  result.normalized = newSeq[float64](points.len)
  result.logError = newSeq[float64](points.len)
  var value: array[1,float64]
  for row,v in points:
    let short = shortRoot(v,g.period)
    evaluateTable(t.log,short,g.period,value)
    result.normalized[row] = exp(value[0]+soft.log[row])
    result.logError[row] = t.log.errors[0]
  if not insertion: return
  result.trace = newSeq[float64](points.len*ops*nt)
  result.traceError = newSeq[float64](points.len*ops)
  var columns = newSeq[float64](t.trace.columns)
  let unmatched = g.unmatchedOperators
  for row,v in points:
    let short = shortRoot(v,g.period)
    evaluateTable(t.trace,short,g.period,columns)
    for op in 0..<ops:
      result.traceError[row*ops+op] = t.trace.errors[op]
      for it in 0..<nt: result.trace[(row*ops+op)*nt+it] = columns[op*nt+it]
    for j,op in unmatched:
      for it in 0..<nt:
        result.trace[(row*ops+op)*nt+it] += soft.trace[(row*unmatched.len+j)*nt+it]

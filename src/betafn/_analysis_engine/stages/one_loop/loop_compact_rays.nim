## Shortest-root radial finite part and paired adaptive angular integrations.
## Conventions and shell constants follow A/GENERAL_COMPACT_MATCHING.md.
import std/[algorithm, math, tables]
import compact, loop_request, loop_compact_fields, loop_compact_rules, loop_compact_refine
import loop_compact_collision, loop_compact_jets, loop_compact_shell, loop_ordinary_sobol
import loop_center_wilson, loop_center_sea, loop_center_flat, loop_sea_request, loop_sea_inputs
import loop_rules, loop_workers, loop_profile, loop_compact_tables

type
  Reals = ptr UncheckedArray[float64]
  Vectors = ptr UncheckedArray[Direction]
  Powers = ptr UncheckedArray[array[4, cint]]
  CompactRayPlan* = object
    request: LoopRequest
    gauge: CompactGauge
    sea: HISQSeaPlan
    seaJets: CenterProjection
    partition: array[2, seq[float64]]
    energy: array[2, seq[float64]]
    powers: array[2, seq[array[4, cint]]]
    cubic: bool
    tables: ref CompactTables
  RadialRows = object
    values, logarithmic, weight, logWeight, errors: seq[float64]
  RayRows = object
    values, errors: seq[float64]
  AngularPrefix = ref object
    rule: RootRule
    streams: array[8, LegacySobol]
    size: int
    values, errors: seq[float64]

const
  flatAngular = 8.0/9
  c2 = (0.5772156649015328606065+ln(2.0))/8-0.5
  fOne = (4+8*ln(1.5))/81
  fH2 = 4.0/27
  jOne = 16.0/81
  logEdgeMean = -0.09616238978363426
  fAB = (9*fOne+3*fH2)/4
  fD2 = (9*fOne-6*fH2)/4
  fD4 = 2*ln(1.5)/9-17.0/72
  fPair = [fAB,(4*fD2-fAB)/3,(16*fD4-12*fD2+fAB)/5]
  seeds = [159'u64,3823,8933,19841,37409,41201,50123,62383]

template data(values: untyped): Reals = cast[Reals](unsafeAddr values[0])
template vectors(values: untyped): Vectors = cast[Vectors](unsafeAddr values[0])
proc expm1(x: float64): float64 {.importc, header: "<math.h>".}

proc hardRectangular(request: LoopRequest; observable: EnergyOperator): seq[float64] =
  let nt = request.times.len
  let width = nt+1
  var geometry: array[4,int64]
  for a,n in request.extents: geometry[a] = n.int64
  var rows = newSeq[tuple[time: float64, index: int]](nt)
  for t,age in request.times: rows[t] = (age,t)
  rows.sort()
  var times = newSeq[float64](nt)
  for t,entry in rows: times[t] = entry.time
  var weight: array[20,float64]
  var energy = newSeq[float64](20*nt)
  let clover = observable == energyClover
  let status = fv_loop_center_flat_rectangular(addr geometry,data(times),nt.cint,request.gaugeC1,
    request.flowC1,loop_compact_fields.energyRectangle(observable),cint(clover),24,data(weight),data(energy))
  if status != 0: raise newException(LoopNumericalError,"rectangular compact hard origin failed")
  result = newSeq[float64](20*width)
  for row in 0..<10:
    let active = if row < 4: 1.0 else: 2.0
    let logHaar = [active/8,active/1280]
    for k,mark in [1.5,9.0/8]:
      let at = 2*row+k
      result[at*width] = -(weight[at]-logHaar[k])/mark
      for t,entry in rows: result[at*width+1+entry.index] = energy[t*20+at]/mark

const tableVolume = 4096

proc ensureTables(plan: CompactRayPlan; evaluations: int; insertion: bool) =
  ## Replace the direct one-root sums by tables once a stage needs more direct
  ## evaluations than a table has nodes. Small lattices and other flows keep the direct
  ## sums. Called between the threaded blocks.
  var volume = 1
  for n in plan.request.extents: volume *= n
  if plan.request.flowC1 != 0 or volume < tableVolume: return
  let workers = max(1,plan.request.workers)
  # The partition magnifies an error of the gauge factor more than the insertion
  # magnifies one of the trace, and the gauge table is the cheap one.
  let logTarget = max(1e-9,2e-6*plan.request.coefficientAtol)
  let traceTarget = max(1e-8,2e-6*plan.request.coefficientAtol)
  # The build is part of the stage that asked for it.
  let label = if insertion: "compact/insertion/tables" else: "compact/partition/tables"
  if not plan.tables.log.active and evaluations > tableNodes(plan.gauge,16):
    timed(label): buildLogTable(plan.tables[],plan.gauge,workers,logTarget)
  if insertion and not plan.tables.trace.active and evaluations > tableNodes(plan.gauge,12):
    timed(label):
      if not plan.tables.log.active: buildLogTable(plan.tables[],plan.gauge,workers,logTarget)
      buildTraceTable(plan.tables[],plan.gauge,workers,traceTarget)

proc prepareCompactRays*(request: LoopRequest; species: openArray[NativeSeaSpecies];
                         sea: HISQSeaPlan): CompactRayPlan =
  if request.observables.len == 0 or request.times.len == 0:
    raise newException(LoopNumericalError,"compact radial rays require projectors and a time grid")
  result.request = request
  result.gauge = initCompactGauge(request)
  new(result.tables)
  result.sea = sea
  if sea != nil:
    result.seaJets = centerProjection(request.extents,species,sea.weights)
  result.cubic = request.extents[0] == request.extents[1] and request.extents[0] == request.extents[2]
  for spec in species:
    if spec.twist[0] != spec.twist[1] or spec.twist[0] != spec.twist[2] or
        2*spec.twist[0] != round(2*spec.twist[0]):
      result.cubic = false

  let nt = request.times.len
  let width = 1+nt
  let columns = nt*request.observables.len
  let ell = result.gauge.ell
  for k in 0..1:
    for p in powersOf(2+2*k):
      result.powers[k].add [p[0].cint,p[1].cint,p[2].cint,p[3].cint]
    result.partition[k] = newSeq[float64](result.powers[k].len)
    result.energy[k] = newSeq[float64](result.powers[k].len*columns)
  for op, observable in request.observables:
    let hard = if request.flowC1 == 0: wilsonHardBasis(request,observable)
               else: hardRectangular(request,observable)
    var diagonal = newSeq[float64](8*width)
    var mixed = newSeq[float64](6*width)
    for a in 0..3:
      for k in 0..1:
        let scale = if k == 0: ell*ell else: ell^4
        for j in 0..<width:
          let at = (2*a+k)*width+j
          diagonal[at] = hard[at]/scale
    for i,(a,b) in centerPlanes:
      for j in 0..<width:
        mixed[i*width+j] = hard[(2*(4+i)+1)*width+j]/ell^4 -
          diagonal[(2*a+1)*width+j]-diagonal[(2*b+1)*width+j]
    var second = newSeq[float64](result.powers[0].len*width)
    var fourth = newSeq[float64](result.powers[1].len*width)
    let clover = observable == energyClover
    let energy = if clover: 0.0 else: loop_compact_fields.energyRectangle(observable)
    let code = rectangularJetBasis(nt.cint,cint(clover),request.gaugeC1,request.flowC1,energy,
      ell,data(request.times),data(diagonal),data(mixed),data(second),data(fourth))
    if code != 0: raise newException(LoopNumericalError,"compact origin coefficients failed")
    for k, marks in [second,fourth]:
      for row in 0..<result.powers[k].len:
        if op == 0: result.partition[k][row] = marks[row*width]
        for t in 0..<nt:
          result.energy[k][row*columns+op*nt+t] = marks[row*width+1+t]

proc seaCoefficients(plan: CompactRayPlan; r, s: Direction): array[2,float64] =
  if plan.sea != nil: flatSeaCoefficients(plan.seaJets,r,s) else: [0.0,0.0]

proc rayOrigin(plan: CompactRayPlan; x, mid: openArray[Direction]; width: int;
               insertion: bool): seq[float64] =
  var second, fourth = newSeq[float64](x.len)
  for i,r in x:
    var s: Direction
    for a in 0..3: s[a] = mid[i][a]+r[a]/2
    let entry = plan.seaCoefficients(r,s)
    second[i] = entry[0]
    fourth[i] = entry[1]
  result = newSeq[float64](x.len*3*width)
  let status = fv_compact_ray_jets(x.len.cint,width.cint,plan.powers[0].len.cint,
    plan.powers[1].len.cint,cint(insertion),vectors(x),vectors(mid),
    cast[Powers](unsafeAddr plan.powers[0][0]),cast[Powers](unsafeAddr plan.powers[1][0]),
    data(plan.partition[0]),data(plan.partition[1]),data(plan.energy[0]),data(plan.energy[1]),
    data(second),data(fourth),data(result))
  if status != 0: raise newException(LoopNumericalError,"compact directional origin failed")

proc density(plan: CompactRayPlan; x, mid: openArray[Direction]; width: int;
             coincident, insertion: bool): RayRows =
  let count = x.len
  let nt = plan.request.times.len
  let ops = plan.request.observables.len
  let rootCount = if coincident: 1 else: 3
  var second = newSeq[Direction](count)
  var roots = newSeq[Direction](rootCount*count)
  for row,r in x:
    for axis in 0..3:
      second[row][axis] = mid[row][axis]+r[axis]/2
      if coincident:
        roots[row][axis] = mid[row][axis]
      else:
        roots[row][axis] = r[axis]
        roots[count+row][axis] = second[row][axis]
        roots[2*count+row][axis] = mid[row][axis]-r[axis]/2
  var weight = if plan.sea == nil: newSeq[float64](count)
               else: compactSeaDeterminants(plan.sea,x,second,plan.request.useGpu)
  if plan.sea == nil:
    for value in weight.mitems: value = 1
  var logs = newSeq[float64](count)
  if plan.sea != nil:
    let logError = seaLogOmission(plan.sea)
    for value in logs.mitems: value = logError
  result.values = newSeq[float64](count*width)
  result.errors = newSeq[float64](count*width)
  if not insertion:
    for value in result.values.mitems: value = 1
  let batch = min(32,max(1,(8 shl 20) div (16*max(plan.request.extents)*min(128,nt))))
  let power = if coincident: 2.0 else: 1.0
  for start in countup(0, roots.high, batch):
    let length = min(batch,roots.len-start)
    let blockValues = if plan.tables.log.active and (not insertion or plan.tables.trace.active):
                        tableRows(plan.tables[],roots.toOpenArray(start,start+length-1),insertion)
                      else:
                        evaluateGauge(plan.gauge,roots.toOpenArray(start,start+length-1),insertion)
    for j in 0..<length:
      let row = (start+j) mod count
      let factor = blockValues.normalized[j]
      weight[row] *= (if coincident: factor*factor else: factor)
      logs[row] += power*blockValues.logError[j]
      if insertion:
        for k in 0..<width:
          result.values[row*width+k] += power*blockValues.trace[j*width+k]
          result.errors[row*width+k] += power*blockValues.traceError[j*ops+k div nt]
  for row in 0..<count:
    let error = expm1(logs[row])
    for k in 0..<width:
      let at = row*width+k
      result.errors[at] = weight[row]*(error*abs(result.values[at])+(1+error)*result.errors[at])
      result.values[at] *= weight[row]

proc radial(plan: CompactRayPlan; mid, normal: openArray[Direction]; aspect: openArray[float64];
            rule: RootRule; width: int; insertion, coincident: bool): RadialRows =
  let rows = aspect.len
  let order = rule.nodes.len
  let samples = rows*order
  var x, t = newSeq[Direction](rows)
  var rx, rt = newSeq[Direction](samples)
  var radius = newSeq[float64](samples)
  var geometry = newSeq[float64](rows*(6+2*order))
  if fv_compact_ray_geometry(rows.cint,order.cint,data(mid),data(normal),data(aspect),
      data(plan.gauge.period),data(rule.nodes),data(rule.weights),data(rule.logWeights),
      data(x),data(t),data(rx),data(rt),data(radius),data(geometry)) != 0:
    raise newException(LoopNumericalError,"compact ray geometry failed")
  let values = density(plan,rx,rt,width,coincident,insertion)
  let jets = rayOrigin(plan,x,t,width,insertion)
  result.values = newSeq[float64](rows*width)
  result.logarithmic = newSeq[float64](rows*width)
  if fv_compact_radial_reduce(rows.cint,order.cint,width.cint,data(geometry),data(radius),
      data(values.values),data(jets),data(result.values),data(result.logarithmic)) != 0:
    raise newException(LoopNumericalError,"compact radial reduction failed")
  result.weight = newSeq[float64](samples)
  result.logWeight = newSeq[float64](samples)
  for row in 0..<rows:
    for j in 0..<order:
      result.weight[row*order+j] = geometry[row*(6+2*order)+6+j]
      result.logWeight[row*order+j] = geometry[row*(6+2*order)+6+order+j]
  result.errors = values.errors

proc sample(plan: CompactRayPlan; points: openArray[float64]; rule: RootRule;
            width: int; insertion: bool): RayRows =
  let rows = points.len div 7
  var mid, normal = newSeq[Direction](rows)
  var aspect, z, zero = newSeq[float64](rows)
  for row in 0..<rows:
    let start = 7*row
    if plan.cubic:
      (mid[row],normal[row]) = cubicDirections(points.toOpenArray(start,start+5))
    else:
      mid[row] = hopf(points[start],points[start+1],points[start+2])
      normal[row] = hopf(points[start+3],points[start+4],points[start+5])
    var cosine = 0.0
    for a in 0..3: cosine += mid[row][a]*normal[row][a]
    cosine = abs(cosine)
    z[row] = points[start+6]
    aspect[row] = 2*sqrt(z[row])/(sqrt(3+cosine*cosine)+cosine)
  let full = radial(plan,mid,normal,aspect,rule,width,insertion,false)
  let zeroNormal = radial(plan,mid,normal,zero,rule,width,insertion,true)
  result.values = newSeq[float64](2*rows*width)
  result.errors = newSeq[float64](2*rows*width)
  let offset = ln(1.5)/2+logEdgeMean+2*c2-(if insertion: 0.0 else: 0.25)
  if fv_compact_sample(rows.cint,rule.nodes.len.cint,width.cint,flatAngular,offset,
      data(z),data(full.values),data(zeroNormal.values),data(zeroNormal.logarithmic),
      data(full.weight),data(zeroNormal.weight),data(zeroNormal.logWeight),data(full.errors),
      data(zeroNormal.errors),data(result.values),data(result.errors)) != 0:
    raise newException(LoopNumericalError,"compact paired angular sample failed")

proc sphereRule(): tuple[points: seq[Direction], weights: seq[float64]] =
  let gauss = unitGauss(3)
  for k,z in gauss.nodes:
    let r = sqrt(z)
    let s = sqrt(1-z)
    for i in 0..8:
      let a = 2*PI*float64(i)/9
      for j in 0..8:
        let b = 2*PI*float64(j)/9
        result.points.add [r*cos(a),r*sin(a),s*cos(b),s*sin(b)]
        result.weights.add gauss.weights[k]/81

proc fourthMomentRule(dim: int): tuple[points: seq[Direction], weights: seq[float64]] =
  let fraction = 2.0/float64(dim+2)
  for i in 0..<dim:
    var axis: Direction
    axis[i] = 1
    result.points.add axis
    axis[i] = -1
    result.points.add axis
    result.weights.add fraction/(2*float64(dim))
    result.weights.add fraction/(2*float64(dim))
  let count = 1 shl dim
  let radius = 1/sqrt(float64(dim))
  for mask in 0..<count:
    var corner: Direction
    for a in 0..<dim: corner[a] = if (mask and (1 shl a)) == 0: -radius else: radius
    result.points.add corner
    result.weights.add (1-fraction)/float64(count)

proc orthogonalMean(plan: CompactRayPlan): float64 =
  if plan.sea == nil: return 0
  let normals = fourthMomentRule(4)
  let directions = fourthMomentRule(3)
  for i,n in normals.points:
    var axis = n
    axis[3] += (if n[3] < 0: -1.0 else: 1.0)
    let scale = 2/radius2(axis)
    for j, direction in directions.points:
      var projection = 0.0
      for a in 0..2: projection += axis[a]*direction[a]
      var s: Direction
      for a in 0..3: s[a] = n[a]/2 + sqrt(3.0)/2*(direction[a]-scale*projection*axis[a])
      result += normals.weights[i]*directions.weights[j]*plan.seaCoefficients(n,s)[1]

proc shell(plan: CompactRayPlan; alpha: openArray[float64]): tuple[logSquared, linear: seq[float64]] =
  let rule = sphereRule()
  let rows = rule.points.len
  let nt = plan.request.times.len
  let energyColumns = plan.request.observables.len*nt
  let width = nt+1
  var seaSecond, seaFourth = newSeq[float64](rows)
  for i,n in rule.points:
    let mark = plan.seaCoefficients(default(Direction),n)
    seaSecond[i] = mark[0]
    seaFourth[i] = mark[1]
  let seaOrthogonal = orthogonalMean(plan)
  var p, v = newSeq[float64](3*nt)
  result.logSquared = newSeq[float64](energyColumns)
  result.linear = newSeq[float64](energyColumns)
  for op in 0..<plan.request.observables.len:
    var angular: array[2,seq[float64]]
    for k in 0..1:
      let terms = plan.powers[k].len
      var coefficients = newSeq[float64](terms*width)
      for term in 0..<terms:
        coefficients[term*width] = plan.partition[k][term]
        for t in 0..<nt:
          coefficients[term*width+1+t] = plan.energy[k][term*energyColumns+op*nt+t]
      angular[k] = newSeq[float64](rows*width)
      let code = fv_compact_apply_jet_basis(rows.cint,terms.cint,width.cint,cint(2+2*k),
        data(rule.points),data(coefficients),data(angular[k]))
      if code != 0: raise newException(LoopNumericalError,"compact shell directional sum failed")
    let status = fv_compact_shell(rows.cint,width.cint,data(rule.points),data(rule.weights),
      data(angular[0]),data(angular[1]),data(seaSecond),data(seaFourth),data(alpha),
      data(fPair),seaOrthogonal,fOne,fH2,jOne,c2,data(p),data(v))
    if status != 0: raise newException(LoopNumericalError,"compact shell harmonic sum failed")
    for t in 0..<nt:
      result.logSquared[op*nt+t] = p[2*nt+t]/2
      result.linear[op*nt+t] = v[2*nt+t]

proc refine(plan: CompactRayPlan; scale, allowance: seq[float64]; insertion: bool): RefinementResult =
  let first = if insertion: 1 else: 3
  let last = if insertion: 14 else: 16
  let columns = scale.len
  let width = columns div 2
  var prefixes: Table[tuple[role, order: int], AngularPrefix]
  var evaluations = 0
  proc read(role, order, level: int): Samples =
    let key = (role,order)
    if not prefixes.hasKey(key):
      var prefix = AngularPrefix(rule: rootRule(order,true),
        values: newSeq[float64](8*columns),errors: newSeq[float64](8*columns))
      for rep,seed in seeds:
        prefix.streams[rep] = compactRaySobol(seed+(if insertion: 0'u64 else: 1879'u64))
      prefixes[key] = prefix
    let prefix = prefixes[key]
    let needed = 1 shl level
    # Three roots and their coincident limit at every radial node of 8 scrambles.
    evaluations += 8*max(0,needed-prefix.size)*order*4
    ensureTables(plan,evaluations,insertion)
    let batch = max(1,min(32,32768 div (order*width)))
    let workers = max(1,plan.request.workers)
    let rule = prefix.rule
    # Blocks keep the order of the serial sum: scramble first, then position.
    # Each stream is drawn here in that order. The workers evaluate the blocks
    # and the sums are added below in block order.
    var blocks: seq[tuple[rep, length: int; points: seq[float64]]]
    proc reduce() =
      var sums = newSeq[float64](blocks.len*2*columns)
      orderedJobs(blocks.len,workers,proc (j: int) =
        let length = blocks[j].length
        let blockRows = sample(plan,blocks[j].points,rule,width,insertion)
        for c in 0..<columns:
          var signed, bound: float64
          for row in 0..<length:
            signed += blockRows.values[row*columns+c]
            bound += blockRows.errors[row*columns+c]
          sums[2*j*columns+c] = signed
          sums[(2*j+1)*columns+c] = bound)
      for j in 0..<blocks.len:
        let rep = blocks[j].rep
        for c in 0..<columns:
          prefix.values[rep*columns+c] += sums[2*j*columns+c]
          prefix.errors[rep*columns+c] += sums[(2*j+1)*columns+c]
      blocks.setLen(0)
    for rep in 0..<8:
      for start in countup(prefix.size,needed-1,batch):
        let length = min(batch,needed-start)
        var points = newSeq[float64](7*length)
        if fv_loop_residual_sobol_draw(addr prefix.streams[rep],length.int64,data(points)) != 0:
          raise newException(LoopNumericalError,"compact angular Sobol stream exhausted")
        for i in 0..<7*length: points[i] += 1.1102230246251565e-16
        blocks.add (rep,length,points)
        if blocks.len >= 4*workers: reduce()
    reduce()
    prefix.size = needed
    result = Samples(rows: 8,columns: columns,
      values: newSeq[float64](8*columns),errors: newSeq[float64](8*columns))
    for i in 0..<result.values.len:
      result.values[i] = (prefix.values[i]/float64(needed))/scale[i mod columns]
      result.errors[i] = (prefix.errors[i]/float64(needed))/scale[i mod columns]
  angularRefine(read,scale,allowance,[],first,last,2,4)

proc compactRays*(plan: CompactRayPlan; scales, allowance: openArray[float64]): seq[CompactRows] =
  let nt = plan.request.times.len
  let rows = plan.request.observables.len
  let cells = nt*rows
  if scales.len != cells or allowance.len != rows:
    raise newException(LoopNumericalError,"invalid compact root scales")
  var volume = 1.0
  for extent in plan.request.extents: volume *= float64(extent)
  var alpha = newSeq[float64](nt)
  for t,age in plan.request.times: alpha[t] = age*age/volume
  var scalars, limits = newSeq[float64](2*cells)
  var baseLimit = Inf
  for i,scale in scales:
    let factor = alpha[i mod nt]/scale
    baseLimit = min(baseLimit,allowance[i div nt]/(2*factor))
    for k in 0..1: scalars[k*cells+i] = 1/factor
  var base: RefinementResult
  timed "compact/partition": base = refine(plan,@[1.0,1.0],@[baseLimit,baseLimit],false)
  if base.exhausted: raise newException(LoopNumericalError,"compact global partition refinement exhausted")
  var boundary: typeof(shell(plan,alpha))
  timed "compact/shell": boundary = shell(plan,alpha)
  for k in 0..1:
    for i in 0..<cells:
      limits[k*cells+i] = allowance[i div nt]-base.total[k]/scalars[k*cells+i]
  var insertion: RefinementResult
  timed "compact/insertion": insertion = refine(plan,scalars,limits,true)
  if insertion.exhausted: raise newException(LoopNumericalError,"compact global insertion refinement exhausted")
  result = newSeq[CompactRows](rows)
  for row in 0..<rows:
    var output = CompactRows(logSquared: newSeq[float64](nt), logarithmic: newSeq[float64](nt),
      constant: newSeq[float64](nt), constantIndicator: newSeq[float64](nt),
      logarithmicIndicator: newSeq[float64](nt), partitionScale: newSeq[float64](nt),
      partition: base.evidence,insertion: insertion.evidence)
    for t in 0..<nt:
      let i = row*nt+t
      let mark = cells+i
      output.logSquared[t] = boundary.logSquared[i]
      output.logarithmic[t] = alpha[t]*(base.value[1]+insertion.value[mark])-boundary.linear[i]
      output.constant[t] = alpha[t]*(base.value[0]+insertion.value[i])
      output.partitionScale[t] = 1/scalars[i]
      output.constantIndicator[t] = insertion.total[i]+base.total[0]/scalars[i]
      output.logarithmicIndicator[t] = insertion.total[mark]+base.total[1]/scalars[mark]
    result[row] = move(output)

const timeNodes = 32

proc barycentric(x: openArray[float64]): seq[float64] =
  result = newSeq[float64](x.len)
  for j in 0..<x.len: result[j] = (if j == 0 or j == x.high: 0.5 else: 1.0)*(if j mod 2 == 0: 1.0 else: -1.0)

proc expandColumns(work: AngularWork; lookup: seq[seq[float64]]; ops, nt, nodes: int): AngularWork =
  ## Interpolate every column of the evidence from the time nodes to the requested times.
  ## The columns are ordered by coefficient, then observable, then time.
  proc expand(row: seq[float64]; magnitude: bool): seq[float64] =
    result = newSeq[float64](2*ops*nt)
    for k in 0..1:
      for op in 0..<ops:
        for t in 0..<nt:
          var value = 0.0
          for j in 0..<nodes: value += lookup[t][j]*row[(k*ops+op)*nodes+j]
          result[(k*ops+op)*nt+t] = if magnitude: max(0.0,value) else: value
  result = work
  proc columns(rows: seq[seq[float64]]; magnitude: bool): seq[seq[float64]] =
    for row in rows: result.add expand(row,magnitude)
  if work.replicates.len > 0 and work.replicates[0].len == 2*ops*nodes:
    result.replicates = columns(work.replicates,false)
  if work.boundedRemainder.len > 0 and work.boundedRemainder[0].len == 2*ops*nodes:
    result.boundedRemainder = columns(work.boundedRemainder,false)
  if work.levelChange.len == 2*ops*nodes: result.levelChange = expand(work.levelChange,true)
  if work.radialIndicator.len == 2*ops*nodes: result.radialIndicator = expand(work.radialIndicator,true)
  if work.indicator.len == 2*ops*nodes: result.indicator = expand(work.indicator,true)

proc compactCoefficients*(request: LoopRequest; species: openArray[NativeSeaSpecies]; sea: HISQSeaPlan;
                          scales, allowance: openArray[float64]): seq[CompactRows] =
  ## The compact rows at the requested flow times. A long time grid is evaluated on
  ## Chebyshev-Lobatto nodes in log time and interpolated: the rows are smooth
  ## functions of time, and the sampled work does not grow with the grid.
  let nt = request.times.len
  let ops = request.observables.len
  var low = Inf
  var high = 0.0
  for age in request.times:
    low = min(low,age)
    high = max(high,age)
  if nt <= timeNodes or high <= low*1.0001:
    var plan: CompactRayPlan
    timed "compact plan": plan = prepareCompactRays(request,species,sea)
    timed "compact": result = compactRays(plan,scales,allowance)
    return
  var logNodes, nodeTimes = newSeq[float64](timeNodes)
  for j in 0..<timeNodes:
    let x = -cos(PI*float64(j)/float64(timeNodes-1))
    logNodes[j] = (ln(low)+ln(high))/2+x*(ln(high)-ln(low))/2
    nodeTimes[j] = exp(logNodes[j])
  nodeTimes[0] = low
  nodeTimes[^1] = high
  var nodeRequest = request
  nodeRequest.times = nodeTimes
  var order = newSeq[int](nt)
  for i in 0..<nt: order[i] = i
  order.sort(proc(a,b: int): int = cmp(request.times[a],request.times[b]))
  var nodeScales = newSeq[float64](ops*timeNodes)
  for j in 0..<timeNodes:
    var k = 0
    while k < nt-2 and request.times[order[k+1]] < nodeTimes[j]: inc k
    let a = order[k]
    let b = order[k+1]
    let step = ln(request.times[b])-ln(request.times[a])
    let w = if step > 0: min(1.0,max(0.0,(ln(nodeTimes[j])-ln(request.times[a]))/step)) else: 0.0
    for op in 0..<ops:
      nodeScales[op*timeNodes+j] = exp((1-w)*ln(scales[op*nt+a])+w*ln(scales[op*nt+b]))
  var plan: CompactRayPlan
  timed "compact plan": plan = prepareCompactRays(nodeRequest,species,sea)
  var rows: seq[CompactRows]
  timed "compact": rows = compactRays(plan,nodeScales,allowance)
  let weights = barycentric(logNodes)
  var volume = 1.0
  for extent in request.extents: volume *= float64(extent)
  var lookup = newSeq[seq[float64]](nt)
  for t,age in request.times:
    var row = newSeq[float64](timeNodes)
    let x = ln(age)
    var hit = -1
    for j in 0..<timeNodes:
      if x == logNodes[j]: hit = j
    if hit >= 0: row[hit] = 1.0
    else:
      var total = 0.0
      for j in 0..<timeNodes:
        row[j] = weights[j]/(x-logNodes[j])
        total += row[j]
      for j in 0..<timeNodes: row[j] /= total
    lookup[t] = row
  proc interpolate(values: seq[float64]): seq[float64] =
    result = newSeq[float64](nt)
    for t in 0..<nt:
      for j in 0..<timeNodes: result[t] += lookup[t][j]*values[j]
  # The scramble rows hold the constant and the single log of every observable on the
  # nodes. They go to the requested times with the same interpolation.
  let insertion = expandColumns(rows[0].insertion,lookup,ops,nt,timeNodes)
  for op in 0..<ops:
    let node = rows[op]
    var output = CompactRows(logSquared: interpolate(node.logSquared),
      logarithmic: interpolate(node.logarithmic), constant: interpolate(node.constant),
      constantIndicator: interpolate(node.constantIndicator),
      logarithmicIndicator: interpolate(node.logarithmicIndicator),
      partitionScale: newSeq[float64](nt), partition: node.partition, insertion: insertion)
    for t,age in request.times:
      output.partitionScale[t] = age*age/volume/scales[op*nt+t]
      output.constantIndicator[t] = max(0.0,output.constantIndicator[t])
      output.logarithmicIndicator[t] = max(0.0,output.logarithmicIndicator[t])
    result.add move(output)

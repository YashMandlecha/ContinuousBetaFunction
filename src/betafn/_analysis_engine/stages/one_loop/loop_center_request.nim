## On-demand finite-lattice center coefficients for the complete request.
import std/[algorithm, math, tables]
import center_kernels, center_projection, loop_center_flat, loop_center_sea
import loop_center_refine, loop_center_time, loop_center_wilson, loop_planar_center_exports, loop_request
import loop_center_jets

type
  Reals = ptr UncheckedArray[float64]
  Indices = ptr UncheckedArray[int64]
  Geometry = array[4, int]
  Permutation = array[4, int64]
  Momentum = array[4, float64]
  Points = ptr UncheckedArray[Momentum]
  Counts = ptr UncheckedArray[cint]
  Cubature = object
    points: Points
    weights: Reals
    count: int64
  Plane = tuple[weight: float64, energy: seq[float64]]
  Background = object
    planes: array[6, Plane]
    mean: seq[float64]
    axisMean: array[4, seq[float64]]   ## the per-axis terms of mean
  JetSource = object
    ## Raw sums behind one observable's projections (sorted times).
    planes: array[6, Plane]
    axisMean: array[4, seq[float64]]
    channels, local: int               ## layout of plane.energy: [t*channels+local]
    weight: array[20, float64]
    energy: seq[float64]
  BackgroundPlan = object
    planar, axis: pointer
    flow: cint
    observables: array[EnergyOperator,int64]
    haar: float64

template reals(values: untyped): Reals = cast[Reals](unsafeAddr values[0])
template pointsBuffer(values: untyped): Points = cast[Points](unsafeAddr values[0])
template indices(values: untyped): Indices = cast[Indices](unsafeAddr values[0])

func pairKey(geometry: Geometry; a,b: int): array[2,int] =
  [min(geometry[a],geometry[b]), max(geometry[a],geometry[b])]

func permutation(first, second: int): Permutation =
  result[0] = int64(first)
  var next = 1
  if second >= 0:
    result[1] = int64(second)
    inc next
  for axis in 0..3:
    if axis != first and axis != second:
      result[next] = int64(axis)
      inc next

proc require(status: cint; error: cstring; context: string) =
  if status != 0:
    let reason = if error == nil or error[0] == '\0': context else: $error
    raise newException(LoopNumericalError,reason)

iterator backgroundBlocks(geometry: Geometry; axes: Permutation; active, batch: int;
    cubature: Cubature): tuple[points: Points, weights: Reals, count: int] =
  if cubature.points == nil:
    var shape: Geometry
    for i, axis in axes: shape[i] = geometry[axis]
    for blockRows in orbitBlocks(shape,(1 shl active)-1,batch):
      yield (pointsBuffer(blockRows.points),reals(blockRows.weights),blockRows.points.len)
  else:
    var nodes = newSeq[Momentum](int(cubature.count))
    var measure = newSeq[float64](int(cubature.count))
    var count: int64
    require(fv_loop_planar_permute_rule(cubature.points,cubature.weights,cubature.count,
      indices(axes),1,cint(active),pointsBuffer(nodes),reals(measure),addr count,nil,0),
      nil, "center cubature permutation failed")
    for start in countup(0,int(count)-1,batch):
      yield (cast[Points](addr nodes[start]), cast[Reals](addr measure[start]),
             min(batch,int(count)-start))

proc prepareBackground(request: LoopRequest; volume: float64): BackgroundPlan =
  var weights = @[request.gaugeC1]
  var clover = @[0'i64]
  proc action(coeff: float64; cloverFlag: int64): int64 =
    for i, entry in weights:
      if entry == coeff and clover[i] == cloverFlag: return int64(i)
    result = int64(weights.len)
    weights.add coeff
    clover.add cloverFlag
  result.flow = cint(action(request.flowC1, 0))
  for observable in request.observables:
    result.observables[observable] =
      action(energyRectangle(observable), int64(observable == energyClover))
  var traces: array[2,float64]
  var message: array[352,char]
  let error = cast[cstring](addr message[0])
  require(fv_loop_planar_center_new(reals(weights),indices(clover),cint(weights.len),
    addr result.planar,reals(traces),error,cint(message.len)), error,"center planar preparation failed")
  result.haar = volume*traces[0]/1440
  if request.flowC1 != 0:
    let status = fv_loop_axis_center_new(reals(weights),indices(clover),cint(weights.len),
      addr result.axis,reals(traces),error,cint(message.len))
    if status != 0:
      fv_loop_planar_center_free(result.planar)
      require(status,error,"center axis preparation failed")

proc background(request: LoopRequest; plan: BackgroundPlan; cubature = Cubature()): Background =
  let nt = request.times.len
  let no = request.observables.len
  let wilson = request.flowC1 == 0
  let times = reals(request.times)
  let gpu = cint(request.useGpu)
  var observables = newSeq[int64](no)
  for i, observable in request.observables: observables[i] = plan.observables[observable]
  var message: array[352,char]
  let error = cast[cstring](addr message[0])
  var cache: Table[array[2,int], Plane]
  var part = newSeq[float64](nt*no)
  let batch = if not wilson: 32 elif request.useGpu: 768 else: 192
  for plane, (a,b) in centerPlanes:
    let key = pairKey(request.extents,a,b)
    if key notin cache:
      var contribution: Plane = (weight: plan.haar, energy: newSeq[float64](nt*no))
      for (p,w,count) in backgroundBlocks(request.extents,permutation(a,b),2,batch,cubature):
        if wilson:
          let columns = 3+5*no
          var marks = newSeq[float64](count*columns)
          require(fv_loop_planar_center(plan.planar,p,int64(count),plan.flow,indices(observables),
            cint(no),gpu,reals(marks),error,cint(message.len)), error,
            "center planar contraction failed")
          for i in 0..<count: contribution.weight += w[i]*marks[i*columns+1]
          if request.useGpu or cubature.points != nil:
            require(fv_center_contract_times(reals(marks),times,w,cint(count),cint(nt),
              1,cint(columns),1,gpu,reals(part)), nil, "center planar heat sum failed")
            for i, value in part: contribution.energy[i] += value
          else:
            fv_center_time_sum(reals(marks),times,w,count,nt,1,columns,1,
              reals(contribution.energy))
        else:
          for i, observable in observables:
            var logWeight = 0.0
            require(rectangularPlanar(plan.planar,p,w,times,cint(count),cint(nt),
              plan.flow,cint(observable),24,addr logWeight,reals(part),error,cint(message.len),request.useGpu),
              error, "rectangular center planar contraction failed")
            if i == 0: contribution.weight += logWeight
            for t in 0..<nt: contribution.energy[t*no+i] += part[t]/2
      cache[key] = move(contribution)
    result.planes[plane] = cache[key]

  var axes: Table[int,seq[float64]]
  part.setLen(nt)
  result.mean = newSeq[float64](nt)
  for a, extent in request.extents:
    if extent notin axes:
      var contribution = newSeq[float64](nt)
      for (p,w,count) in backgroundBlocks(request.extents,permutation(a,-1),1,
          (if wilson: 2048 else: 32),cubature):
        if wilson:
          var marks = newSeq[float64](count*4)
          fv_center_axis_mean(cast[Reals](p),count,request.gaugeC1,reals(marks))
          if request.useGpu or cubature.points != nil:
            require(fv_center_contract_times(reals(marks),times,w,cint(count),cint(nt),
              1,4,0,gpu,reals(part)), nil, "center induced mean heat sum failed")
            for t, value in part: contribution[t] += value
          else:
            fv_center_time_sum(reals(marks),times,w,count,nt,1,4,0,reals(contribution))
        else:
          require(fv_loop_axis_center_rectangular(plan.axis,p,w,times,cint(count),cint(nt),
            plan.flow,reals(part),error,cint(message.len)), error, "rectangular center induced mean failed")
          for t, value in part: contribution[t] += value
      axes[extent] = move(contribution)
    for t, value in axes[extent]: result.mean[t] += value
    result.axisMean[a] = axes[extent]

proc commuting(request: LoopRequest; observable: EnergyOperator;
               shape: array[4,int64]): tuple[weight: array[20,float64], energy: seq[float64]] =
  let nt = request.times.len
  result.energy = newSeq[float64](nt*20)
  if request.flowC1 == 0:
    let hard = wilsonHardBasis(request,observable)
    const scale = [1.5,9.0/8]
    const haar = [1.0/8,1.0/1280]
    for i in 0..<20:
      let grade = i mod 2
      let active = if i < 8: 1.0 else: 2.0
      let offset = i*(1+nt)
      result.weight[i] = active*haar[grade]-scale[grade]*hard[offset]
      for t in 0..<nt: result.energy[t*20+i] = scale[grade]*hard[offset+1+t]
  else:
    require(rectangularFlat(unsafeAddr shape,reals(request.times),cint(nt),
      request.gaugeC1,request.flowC1,energyRectangle(observable),cint(observable == energyClover),
      24,reals(result.weight),reals(result.energy),request.useGpu), nil,
      "rectangular commuting center sum failed")

proc refine(request: LoopRequest; plan: BackgroundPlan; scales: openArray[float64];
    allowance: float64; gauge2,gauge4,q2,q4,indicator: var seq[float64];
    orders: var seq[cint]; sources: ptr seq[JetSource] = nil) =
  let nt = request.times.len
  let no = request.observables.len
  var pending = request
  var shape: array[4,cint]
  var shape64: array[4,int64]
  for i, extent in request.extents:
    shape[i] = cint(extent)
    shape64[i] = int64(extent)
  var priority = newSeq[cint](no)
  for i, observable in request.observables:
    priority[i] = cint(observable != energyClover and energyRectangle(observable) == request.gaugeC1)
  var limits = newSeq[float64](nt*no)
  for value in limits.mitems: value = allowance
  # With sources, keep the sums of the latest order. An observable's projection is formed
  # from them right after they are computed, when its order is accepted.
  let capture = sources != nil
  var latest: Background
  var captured = newSeq[JetSource](if capture: no else: 0)
  proc sample(count: int64; channels: cint; points, weights, logs, energy, mean: Reals): cint =
    let rule = Cubature(points: cast[Points](points),weights: weights,count: count)
    let sums = background(pending,plan,rule)
    if capture: latest = sums
    for p, plane in sums.planes:
      logs[p] = plane.weight
      for t in 0..<nt:
        for channel in 0..<int(channels):
          energy[(channel*nt+t)*6+p] = plane.energy[t*int(channels)+channel]
    for t, value in sums.mean: mean[t] = value
    0
  proc flat(channel: cint; weight, energy: Reals): cint =
    let sum = commuting(request,request.observables[channel],shape64)
    for i, value in sum.weight: weight[i] = value
    for i, value in sum.energy: energy[i] = value
    if capture:
      let local = pending.observables.find(request.observables[channel])
      captured[channel] = JetSource(planes: latest.planes,axisMean: latest.axisMean,
        channels: pending.observables.len,local: local,weight: sum.weight,energy: sum.energy)
    0
  proc retain(channels: cint; remaining: Indices): cint =
    var selected = newSeq[EnergyOperator](int(channels))
    for i in 0..<int(channels): selected[i] = pending.observables[remaining[i]]
    pending.observables = move(selected)
    0
  var maximum: float64
  let status = refineOrders(cast[Counts](addr shape[0]),cint(no),cint(nt),reals(request.times),
    reals(scales),reals(limits),cast[Counts](addr priority[0]),sample,flat,retain,reals(gauge2),
    reals(gauge4),reals(q2),reals(q4),reals(indicator),cast[Counts](addr orders[0]),addr maximum)
  if status == 3:
    raise newException(LoopNumericalError,"one-loop noncommuting center sum did not converge at order 16; largest normalized change " & $maximum)
  require(status,nil,"native center refinement failed")
  if capture: sources[] = move(captured)

proc resolvedJets(request: LoopRequest; volume: float64; sea: ptr CenterProjection;
    source: JetSource; gauge2, gauge4, q2, q4: openArray[float64];
    hard2: array[16,float64]; hard4: array[3,float64]; order: seq[int]): CenterJets =
  ## Copy one observable's sums and projections to the requested times.
  let nt = order.len
  result.volume = volume
  result.ell = sqrt(sqrt(volume))
  result.times = request.times
  result.flatWeight = source.weight
  result.flatEnergy = newSeq[float64](nt*20)
  result.planeEnergy = newSeq[float64](nt*6)
  result.axisMean = newSeq[float64](nt*4)
  result.q2 = newSeq[float64](nt*16)
  result.q4 = newSeq[float64](nt*3)
  for p in 0..5: result.planeWeight[p] = source.planes[p].weight
  for t, position in order:
    for i in 0..19: result.flatEnergy[t*20+i] = source.energy[position*20+i]
    for p in 0..5:
      result.planeEnergy[t*6+p] = source.planes[p].energy[position*source.channels+source.local]
    for a in 0..3: result.axisMean[t*4+a] = source.axisMean[a][position]
    for k in 0..15: result.q2[t*16+k] = q2[position*16+k]
    for k in 0..2: result.q4[t*3+k] = q4[position*3+k]
  for k in 0..15: result.gauge2[k] = gauge2[k]
  for k in 0..2: result.gauge4[k] = gauge4[k]
  result.hard2 = hard2
  result.hard4 = hard4
  if sea != nil:
    result.sea = true
    result.seaQuadratic = seaQuadratic(sea[])
    result.seaQuarticR = seaQuarticR(sea[])
    result.seaCommutator = sea.commutator
    result.seaCommutatorPlanes = sea.commutatorPlanes
    result.seaCommutatorAxes = sea.commutatorAxes

proc evaluateCenter*(request: LoopRequest; sea: ptr CenterProjection = nil;
    scales: openArray[float64] = []; allowance = 0.0;
    jets: ptr seq[CenterJets] = nil): seq[CenterRows] =
  ## Compute the finite center sums in bounded momentum blocks. When given
  ## A0 scales and an allowance, refine the signed noncommuting contribution.
  ## With jets, also return the resolved jets behind each observable's projections.
  if request.times.len == 0 or request.observables.len notin 1..3 or
      (sea == nil and request.sea.len > 0):
    raise newException(LoopNumericalError,"invalid finite-lattice center request")
  var volume = 1.0
  var shape: array[4,int64]
  for i, extent in request.extents:
    if extent < 1: raise newException(LoopNumericalError,"invalid center lattice extent")
    volume *= float64(extent)
    shape[i] = int64(extent)
  var sorted = request
  sorted.times = @[]
  for time in request.times:
    if not (time > 0 and time < Inf):
      raise newException(LoopNumericalError,"center flow times must be finite and positive")
    sorted.times.add time
  sorted.times.sort
  var count = 1
  for i in 1..<sorted.times.len:
    if sorted.times[i] != sorted.times[count-1]:
      sorted.times[count] = sorted.times[i]
      inc count
  sorted.times.setLen(count)
  let nt = sorted.times.len
  let no = request.observables.len
  let times = reals(sorted.times)
  var order = newSeq[int](request.times.len)
  for t, time in request.times: order[t] = lowerBound(sorted.times,time)
  var gauge2 = newSeq[float64](16*no)
  var gauge4 = newSeq[float64](3*no)
  var q2 = newSeq[float64](nt*16*no)
  var q4 = newSeq[float64](nt*3*no)
  var indicator = newSeq[float64](nt*no)
  var orders = newSeq[cint](no)
  var sources: seq[JetSource]
  let plan = prepareBackground(sorted,volume)
  defer:
    fv_loop_planar_center_free(plan.planar)
    fv_loop_planar_center_free(plan.axis)
  let refineCenter = allowance > 0.0 and volume > 1.0
  if not (allowance >= 0.0 and allowance < Inf):
    raise newException(LoopNumericalError,"invalid center refinement allowance")
  if refineCenter:
    if scales.len != order.len*no:
      raise newException(LoopNumericalError,"invalid center refinement scale or allowance")
    var sortedScales = newSeq[float64](nt*no)
    for a in 0..<no:
      for t, position in order:
        let scale = scales[a*order.len+t]
        if not (scale > 0 and scale < Inf):
          raise newException(LoopNumericalError,"center refinement requires positive A0")
        sortedScales[a*nt+position] = scale
    refine(sorted,plan,sortedScales,allowance,gauge2,gauge4,q2,q4,indicator,orders,
           (if jets != nil: addr sources else: nil))
  else:
    let sums = background(sorted,plan)
    var planeWeight: array[6,float64]
    for p, plane in sums.planes: planeWeight[p] = plane.weight
    var planeEnergy = newSeq[float64](nt*6)
    for a, observable in request.observables:
      let flat = commuting(sorted,observable,shape)
      for p, plane in sums.planes:
        for t in 0..<nt: planeEnergy[t*6+p] = plane.energy[t*no+a]
      fv_center_project(times,reals(flat.weight),reals(flat.energy),reals(planeWeight),
        reals(planeEnergy),reals(sums.mean),nt,volume,cast[Reals](addr gauge2[a*16]),
        cast[Reals](addr gauge4[a*3]),cast[Reals](addr q2[a*nt*16]),cast[Reals](addr q4[a*nt*3]))
      if jets != nil:
        sources.add JetSource(planes: sums.planes,axisMean: sums.axisMean,channels: no,local: a,
          weight: flat.weight,energy: flat.energy)
  var reduced = newSeq[float64](nt*14)
  proc row(index: int): seq[float64] =
    result = newSeq[float64](order.len)
    for t, position in order: result[t] = reduced[index*nt+position]
  result = newSeq[CenterRows](no)
  for a, observable in request.observables:
    var hard2: array[16,float64]
    var hard4: array[3,float64]
    fv_center_hard_weight(sea,cast[Reals](addr gauge2[a*16]),cast[Reals](addr gauge4[a*3]),
      reals(hard2),reals(hard4))
    require(fv_loop_center_reduce_request(addr shape,times,reals(hard2),reals(hard4),
      cast[Reals](addr q2[a*nt*16]),cast[Reals](addr q4[a*nt*3]),cint(nt),
      request.gaugeC1,request.flowC1,energyRectangle(observable),
      cint(observable == energyClover),reals(reduced)), nil, "center coefficient reduction failed")
    for value in reduced:
      if value.classify in {fcNan,fcNegInf,fcInf}:
        raise newException(LoopNumericalError,"nonfinite finite-lattice center coefficients")
    result[a].a3 = {"R": row(0), "I3": row(1)}.toTable
    result[a].z1 = {"R": row(2), "I3": row(3)}.toTable
    const names = ["R2","U","Z","F_S","Delta_E","RI3","P6_squared"]
    # Keep the degree-twelve term when it is nonzero at any requested time.
    var degreeTwelve = false
    for t in 0..<nt:
      if reduced[10*nt+t] != 0: degreeTwelve = true
    for i, name in names:
      if i < 6 or degreeTwelve: result[a].inner[name] = row(4+i)
    result[a].innerConstant = row(11)
    result[a].logSquared = row(12)
    result[a].logarithmic = row(13)
    result[a].constantIndicator = newSeq[float64](order.len)
    for t, position in order: result[a].constantIndicator[t] = indicator[a*nt+position]
    result[a].order = int(orders[a])
    if jets != nil:
      jets[].add resolvedJets(request,volume,sea,sources[a],gauge2.toOpenArray(a*16,a*16+15),
        gauge4.toOpenArray(a*3,a*3+2),q2.toOpenArray(a*nt*16,(a+1)*nt*16-1),
        q4.toOpenArray(a*nt*3,(a+1)*nt*3-1),hard2,hard4,order)

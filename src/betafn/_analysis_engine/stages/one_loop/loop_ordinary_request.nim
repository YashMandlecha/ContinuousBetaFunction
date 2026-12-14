## Request-local Wilson Sobol allocation, nested sampling, and exact replay.
import std/[bitops, math]
import loop_ordinary_batch, loop_ordinary_grid, loop_ordinary_sobol, loop_ordinary_times
import loop_request, loop_sea_inputs, loop_sea_sample, residual, loop_workers

const
  ValidationSeeds = [39'u64,119,331,873,1031,1331,1597,1879]
  AllocationSeeds = [7301'u64,7411,7537,7649,7753,7867,7979,8089]
  MaximumPairLevel = 26

type
  RealBuffer = ptr UncheckedArray[float64]
  ResidualInput = object
    shape: array[4, int64]
    times, energies, scale, allowance: seq[float64]
    seeds, pilots: seq[uint64]
    species: seq[NativeSeaSpecies]
    sheetWeights: array[81, float64]
    gauge: float64
    maxLevel, workers: int
    stratified, includeSquare, includeLocal, onGpu: bool
  LevelBuffer = object
    gauge, sea, gaugeAbs, seaAbs: seq[float64]
    addition, additionError: seq[float64]
    previous, previousChange, previousError, olderError: seq[float64]

proc reduce(rows: TriangleRows; src: openArray[float64]; nodeCount: int; output: var openArray[float64]) =
  for i in 0..<nodeCount:
    var total = 0.0
    for blockId in 0..<rows.blocks: total += src[i*rows.blocks+blockId]
    output[i] += total

proc allocateStrata(batch: var TriangleBatch; seeds: openArray[uint64]; times: int;
                    plan: ptr ResidualTime; input: ResidualInput): seq[int64] =
  let groups = batch.groups
  let no = input.energies.len
  var scores = newSeq[float64](groups)
  for group in 0..<groups:
    var nodes = newSeq[float64](seeds.len*no*times)
    var bounds = newSeq[float64](seeds.len*no*11)
    var done = 0
    template flush() =
      let rows = batch.evaluate(input.energies)
      for b in 0..<rows.blocks:
        let replicate = (done+b*PartialRows) div PilotRows
        for c in 0..<no*times: nodes[replicate*no*times+c] += rows.nodes[c*rows.blocks+b]
        for c in 0..<no*11: bounds[replicate*no*11+c] += rows.absolute[c*rows.blocks+b]
      done += rows.blocks*PartialRows
    for seed in seeds:
      var stream = residualSobol(8,seed,group.int64)
      var remaining = PilotRows
      while remaining > 0:
        let count = min(remaining,batch.capacity-batch.filled)
        batch.append(stream,count,group)
        remaining -= count
        if batch.filled == batch.capacity: flush()
    if batch.filled > 0: flush()
    if plan != nil:
      var expanded = newSeq[float64](seeds.len*input.scale.len)
      var errors = newSeq[float64](expanded.len)
      fv_loop_residual_time_expand(plan,int64(seeds.len*no),ptrData(nodes),ptrData(bounds),
        ptrData(expanded),ptrData(errors))
      nodes = move(expanded)
    scores[group] = fv_residual_pilot_variance(seeds.len.int64,input.scale.len.int64,
      ptrData(nodes),ptrData(input.scale))
    if scores[group].classify in {fcNan,fcInf,fcNegInf}:
      raise newException(LoopNumericalError,"nonfinite Wilson residual pilot variance")
  result.setLen(groups)
  fv_residual_allocate(groups.cint,64,ptrData(scores),ptrData(result))

proc repeatSample(batch: var TriangleBatch; streams: var openArray[LegacySobol];
                  counts: openArray[int64]; increment: int; energies: openArray[float64];
                  nodes, absolute: var openArray[float64]) =
  template flush() =
    let rows = batch.evaluate(energies)
    rows.reduce(rows.nodes,nodes.len,nodes)
    rows.reduce(rows.absolute,absolute.len,absolute)
  if counts.len == 0:
    var remaining = increment
    while remaining > 0:
      let count = min(remaining,batch.capacity)
      batch.append(streams[0],count,-1)
      flush()
      remaining -= count
    return
  for group, allocated in counts:
    var remaining = increment*int(allocated) div 64
    let scale = 64.0/(float64(allocated)*float64(counts.len))
    while remaining > 0:
      let room = min(remaining,batch.capacity-batch.filled)
      let count = 1 shl fastLog2(room)
      batch.append(streams[group],count,group,scale)
      remaining -= count
      if batch.filled == batch.capacity: flush()
  if batch.filled > 0: flush()

proc extract(input: ResidualInput; indices: openArray[int]): ResidualInput =
  result = input
  result.energies = @[]
  result.scale = @[]
  result.allowance = @[]
  let nt = input.times.len
  for i in indices:
    result.energies.add input.energies[i]
    result.scale.add input.scale.toOpenArray(i*nt,(i+1)*nt-1)
    result.allowance.add input.allowance.toOpenArray(i*nt,(i+1)*nt-1)

proc openTimePlan(times: openArray[float64]; plan: var ptr ResidualTime): seq[float64] =
  result.setLen(times.len)
  var nodes, compressed: cint
  var handle: pointer
  var error: array[512, char]
  let message = cast[cstring](addr error[0])
  if fv_loop_residual_time_plan(ptrData(times),times.len.cint,1e-16,ptrData(result),
      addr nodes,addr compressed,addr handle,message,error.len.cint) != 0:
    raise newException(LoopNumericalError,$message)
  plan = cast[ptr ResidualTime](handle)
  if compressed != 0:
    result.setLen(int(nodes))
  else:
    fv_loop_residual_time_free(plan)
    plan = nil
    result = @times

proc evidence(input: ResidualInput; storage: var LevelBuffer; observable, level, stage, size,
              nodes: int; plan: ptr ResidualTime; counts: openArray[int64];
              row: var OrdinaryRows): tuple[passed, ambiguous: bool; worst: float64] =
  let nt = input.times.len
  let replicas = input.seeds.len
  let offset = observable*nt
  let obs = input.energies.len
  var gauge = newSeq[float64](replicas*nodes)
  var sea = newSeq[float64](gauge.len)
  var gaugeAbs = newSeq[float64](replicas*11)
  var seaAbs = newSeq[float64](gaugeAbs.len)
  for r in 0..<replicas:
    let start = r*obs+observable
    for t in 0..<nodes:
      gauge[r*nodes+t] = storage.gauge[start*nodes+t]/float64(size)
      sea[r*nodes+t] = storage.sea[start*nodes+t]/float64(size)
    if plan != nil:
      for c in 0..<11:
        gaugeAbs[r*11+c] = storage.gaugeAbs[start*11+c]/float64(size)
        seaAbs[r*11+c] = storage.seaAbs[start*11+c]/float64(size)
  var currentError: seq[float64]
  if plan != nil:
    var gaugeAges, seaAges, seaError: seq[float64]
    currentError.setLen(replicas*nt)
    gaugeAges.setLen(currentError.len)
    seaAges.setLen(currentError.len)
    seaError.setLen(currentError.len)
    fv_loop_residual_time_expand(plan,replicas.int64,ptrData(gauge),ptrData(gaugeAbs),
      ptrData(gaugeAges),ptrData(currentError))
    fv_loop_residual_time_expand(plan,replicas.int64,ptrData(sea),ptrData(seaAbs),
      ptrData(seaAges),ptrData(seaError))
    for i in 0..<currentError.len:
      let cell = offset+i mod nt
      currentError[i] = (currentError[i]+seaError[i]+storage.additionError[cell])/input.scale[cell]
    gauge = move(gaugeAges)
    sea = move(seaAges)
  var gaugeRows, seaRows: seq[float64]
  gaugeRows.setLen(replicas*nt)
  seaRows.setLen(gaugeRows.len)
  var mean = newSeq[float64](nt)
  var change = newSeq[float64](nt)
  var changes = newSeq[float64](nt)
  var indicator = newSeq[float64](nt)
  fv_loop_residual_time_level(ptrData(gauge),ptrData(sea),cast[RealBuffer](addr storage.addition[offset]),
    cast[RealBuffer](unsafeAddr input.scale[offset]),cast[RealBuffer](addr storage.previous[offset]),
    cast[RealBuffer](addr storage.previousChange[offset]),replicas.int64,nt.int64,stage.cint,
    ptrData(gaugeRows),ptrData(seaRows),ptrData(mean),ptrData(change),ptrData(changes),ptrData(indicator))
  var meanBound = newSeq[float64](nt)
  var indicatorBound = newSeq[float64](nt)
  let errorStart = observable*replicas*nt
  if stage >= 2:
    if plan != nil:
      fv_loop_residual_time_refinement(ptrData(currentError),cast[RealBuffer](addr storage.previousError[errorStart]),
        cast[RealBuffer](addr storage.olderError[errorStart]),replicas.int64,nt.int64,
        ptrData(meanBound),ptrData(indicatorBound))
    result.passed = true
    result.ambiguous = plan != nil
    for t in 0..<nt:
      let limit = input.allowance[offset+t]
      if indicator[t]-indicatorBound[t] > limit: result.ambiguous = false
      indicator[t] = (indicator[t]+meanBound[t])+indicatorBound[t]
      if not (indicator[t] <= limit): result.passed = false
      result.worst = max(result.worst,indicator[t])
    result.ambiguous = result.ambiguous and not result.passed
  if result.passed:
    row.level = level
    row.raw.setLen(nt)
    for t in 0..<nt: row.raw[t] = input.scale[offset+t]*mean[t]
    row.bosonicReplicates.setLen(replicas)
    row.seaReplicates.setLen(replicas)
    for r in 0..<replicas:
      row.bosonicReplicates[r] = gaugeRows[r*nt..<(r+1)*nt]
      row.seaReplicates[r] = seaRows[r*nt..<(r+1)*nt]
    row.change = move(changes)
    row.constantIndicator = move(indicator)
    row.timeMeanBound = move(meanBound)
    row.timeIndicatorBound = move(indicatorBound)
    for count in counts: row.stratumCounts.add int(count)*(1 shl stage)
  for t in 0..<nt:
    storage.previous[offset+t] = mean[t]
    if stage > 0: storage.previousChange[offset+t] = change[t]
  if plan != nil:
    for i in 0..<currentError.len:
      storage.olderError[errorStart+i] = storage.previousError[errorStart+i]
      storage.previousError[errorStart+i] = currentError[i]

proc refine(input: ResidualInput; exact: bool; supplied: openArray[int64]): seq[OrdinaryRows] =
  let ages = input.times
  let observables = input.energies.len
  let replicas = input.seeds.len
  var plan: ptr ResidualTime
  let nodes = if exact: ages else: openTimePlan(ages,plan)
  defer: fv_loop_residual_time_free(plan)
  var batch = initTriangleBatch(input.shape,nodes,max(ages),input.gauge,
    input.includeSquare,input.includeLocal,input.onGpu)
  defer: batch.close()
  let groupCount = if input.stratified: batch.groups else: 1
  let firstLevel = if input.stratified: 6 else: 8
  let lastLevel = input.maxLevel-(if groupCount == 1: 0 else: fastLog2(groupCount-1)+1)
  var counts: seq[int64]
  if input.stratified:
    if supplied.len == 0:
      counts = allocateStrata(batch,input.pilots,nodes.len,plan,input)
    else:
      counts = @supplied
      if counts.len != groupCount:
        raise newException(LoopNumericalError,"incorrect residual heat stratum counts")
      for count in counts:
        if count < 8 or count > 64*groupCount or (count and (count-1)) != 0:
          raise newException(LoopNumericalError,"invalid residual heat stratum allocation")
  var sampler: SeaSampler
  if input.species.len > 0:
    sampler = initSeaSampler([int(input.shape[0]),int(input.shape[1]),int(input.shape[2]),int(input.shape[3])],
      input.species,input.sheetWeights,min(ages),max(ages))
  defer: sampler.closeSeaSampler()
  var gaugeStreams = newSeq[LegacySobol](replicas*groupCount)
  var seaStreams: seq[LegacySobol]
  var active: seq[int]
  for j in 0..<observables: active.add j
  for i, seed in input.seeds:
    if input.stratified:
      for group in 0..<groupCount:
        gaugeStreams[i*groupCount+group] = residualSobol(8,seed,group.int64)
    else:
      gaugeStreams[i] = residualSobol(10,seed)
    if input.species.len > 0: seaStreams.add residualSobol(11,seed)
  var storage = LevelBuffer(gauge:newSeq[float64](replicas*observables*nodes.len),
    sea:newSeq[float64](replicas*observables*nodes.len),
    gaugeAbs:newSeq[float64](replicas*observables*11),seaAbs:newSeq[float64](replicas*observables*11),
    previous:newSeq[float64](observables*ages.len),previousChange:newSeq[float64](observables*ages.len))
  storage.addition.setLen(observables*ages.len)
  storage.additionError.setLen(storage.addition.len)
  if input.includeLocal:
    let ward = wardAddback(batch,input.energies,plan != nil,input.onGpu)
    if plan == nil:
      storage.addition = ward.nodes
    else:
      fv_loop_residual_time_expand(plan,observables.int64,ptrData(ward.nodes),ptrData(ward.absolute),
        ptrData(storage.addition),ptrData(storage.additionError))
  if plan != nil:
    storage.previousError.setLen(replicas*observables*ages.len)
    storage.olderError.setLen(replicas*observables*ages.len)
  result.setLen(observables)
  # The scrambles are independent. With worker threads and no sampled sea, each
  # scramble after the first evaluates in a batch of its own, so that every
  # scramble keeps the arithmetic of the serial pass.
  let shared = seaStreams.len == 0 and input.workers > 1
  var others = newSeq[TriangleBatch](if shared: replicas-1 else: 0)
  var opened = newSeq[bool](others.len)
  defer:
    for other in others.mitems: other.close()
  var size, worstIndex = 0
  var worst = 0.0
  for level in firstLevel..lastLevel:
    let increment = (1 shl level)-size
    let nt = nodes.len
    var energies: seq[float64]
    for i in active: energies.add input.energies[i]
    orderedJobs(replicas,(if shared: input.workers else: 1),proc (replica: int) =
      var gauge, sea, gaugeAbs, seaAbs: seq[float64]
      gauge.setLen(active.len*nt)
      sea.setLen(gauge.len)
      gaugeAbs.setLen(active.len*11)
      seaAbs.setLen(gaugeAbs.len)
      let first = replica*groupCount
      if shared and replica > 0:
        if not opened[replica-1]:
          others[replica-1] = initTriangleBatch(input.shape,nodes,max(ages),input.gauge,
            input.includeSquare,input.includeLocal,input.onGpu)
          opened[replica-1] = true
        repeatSample(others[replica-1],gaugeStreams.toOpenArray(first,first+groupCount-1),counts,
          increment,energies,gauge,gaugeAbs)
      else:
        repeatSample(batch,gaugeStreams.toOpenArray(first,first+groupCount-1),counts,
          increment,energies,gauge,gaugeAbs)
      if seaStreams.len > 0:
        sampledSea(sampler,seaStreams[replica],increment,nodes,energies,input.gauge,
          plan != nil,input.onGpu,sea,seaAbs)
      # Each scramble owns its rows of the level sums.
      for j, i in active:
        let goal = replica*observables+i
        for t in 0..<nt:
          storage.gauge[goal*nt+t] += gauge[j*nt+t]
          storage.sea[goal*nt+t] += sea[j*nt+t]
        for c in 0..<11:
          storage.gaugeAbs[goal*11+c] += gaugeAbs[j*11+c]
          storage.seaAbs[goal*11+c] += seaAbs[j*11+c])
    size += increment
    var later, replay: seq[int]
    worst = -Inf
    for i in active:
      let check = evidence(input,storage,i,level,level-firstLevel,size,nt,plan,counts,result[i])
      if check.ambiguous:
        replay.add i
      elif not check.passed:
        later.add i
        if check.worst > worst:
          worst = check.worst
          worstIndex = i
    if replay.len > 0:
      batch.close()
      sampler.closeSeaSampler()
      let exactRows = refine(input.extract(replay),true,counts)
      for j, i in replay: result[i] = exactRows[j]
    if later.len == 0: return
    active = move(later)
  raise newException(LoopNumericalError,"ordinary one-loop lattice sum exhausted level " & $lastLevel &
    " for observable " & $worstIndex & "; largest normalized indicator " & $worst)

proc wilsonResidual*(request: LoopRequest; scale, allowance: openArray[float64];
                     species: openArray[NativeSeaSpecies]; sheetWeights: array[81,float64];
                     exact = false; includeLocal = false; includeSquare = false): seq[OrdinaryRows] =
  ## Scale and allowance share the flattened observable by age ordering.
  let width = request.observables.len*request.times.len
  if width == 0 or scale.len != width or allowance.len != width:
    raise newException(LoopNumericalError,"inconsistent ordinary residual request grids")
  let stratified = request.stratifiedCubics and species.len == 0 and not includeLocal and not includeSquare
  var input = ResidualInput(times: request.times, scale: @scale, allowance: @allowance,
    seeds: @ValidationSeeds, pilots: @AllocationSeeds, species: @species, sheetWeights: sheetWeights,
    gauge: request.gaugeC1, maxLevel: MaximumPairLevel, stratified: stratified, includeSquare: includeSquare,
    includeLocal: includeLocal, onGpu: request.useGpu, workers: max(1,request.workers))
  for axis, n in request.extents: input.shape[axis] = n.int64
  for operator in request.observables:
    input.energies.add (case operator
      of energyPlaquette: 0.0
      of energySymanzik: -1.0/12
      of energyClover: NaN)
  refine(input,exact,[])

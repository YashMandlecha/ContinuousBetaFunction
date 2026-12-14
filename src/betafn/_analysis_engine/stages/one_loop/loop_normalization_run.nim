## Evaluate the bare-coupling normalization on a common request grid.
import std/[json, math]
import loop_request, loop_tree, loop_matching
import loop_center_request, loop_center_sea, loop_sea_inputs, loop_sea_request
import loop_ordinary_evaluation, loop_profile
import loop_center_jets, loop_constant_mode

type ConstantModeResult = object
  trees: seq[seq[float64]]
  rows: seq[ConstantModeRows]
  integral: ConstantModeNodes
  ordinary: seq[OrdinaryRows]
  matching: float64
  continuum: seq[float64]
  ordinaryIncluded: bool

proc evaluateConstantMode(request: LoopRequest; settings: ConstantModeSettings): ConstantModeResult =
  ## N_L(g, τ) with the constant modes integrated exactly (loop_constant_mode).
  ## The center stage supplies resolved jets at the integration time nodes.
  stageSeconds.setLen(0)
  result.ordinaryIncluded = settings.ordinary
  let nt = request.times.len
  let count = request.observables.len
  if count == 0 or nt == 0:
    raise newException(LoopNumericalError,"missing one-loop observables or flow times")
  if request.gaugeC1 != -1.0/12:
    raise newException(LoopNumericalError,"physical one-loop normalization requires tree-level Lüscher–Weisz gauge action")
  if request.flowC1 != 0:
    raise newException(LoopNumericalError,"the constant-mode normalization requires Wilson flow")
  if request.aMu <= 0 or request.coefficientAtol <= 0 or
      request.aMu.classify in {fcNan,fcInf,fcNegInf} or
      request.coefficientAtol.classify in {fcNan,fcInf,fcNegInf}:
    raise newException(LoopNumericalError,"one-loop request requires positive finite scale and tolerance")
  for age in request.times:
    if age <= 0 or age.classify in {fcNan,fcInf,fcNegInf}:
      raise newException(LoopNumericalError,"one-loop flow times must be finite and positive")
  var species: seq[NativeSeaSpecies]
  var copies = 0
  for s in request.sea:
    if s.mass < 0 or s.mass.classify in {fcNan,fcInf,fcNegInf} or s.multiplicity < 1 or
        copies > high(int)-s.multiplicity:
      raise newException(LoopNumericalError,"invalid resolved HISQ determinant")
    species.add NativeSeaSpecies(mass: s.mass,power: s.multiplicity.int64,twist: s.twists)
    copies += s.multiplicity
  var sea: typeof(prepareHISQSea(request.extents,species))
  var projection: CenterProjection
  var weights: array[81,float64]
  timed "sea":
    if copies > 0:
      sea = prepareHISQSea(request.extents,species)
      weights = sea.weights
      projection = centerProjection(request.extents,species,weights)
  let seaPlan = if sea != nil: addr projection else: nil
  timed "tree": result.trees = treeCoefficients(request)
  var a0, centerError = newSeq[float64](count*nt)
  for op, row in result.trees:
    for t, value in row: a0[op*nt+t] = value
  let centerAllowance = if request.usesBoundedOrdinary: request.coefficientAtol/9 else: 0.0
  if settings.ordinary:
    var center: typeof(evaluateCenter(request,nil,a0,centerAllowance))
    timed "center":
      center = evaluateCenter(request,seaPlan,a0,centerAllowance)
    for op,row in center:
      for t,value in row.constantIndicator: centerError[op*nt+t] = value
    timed "ordinary":
      result.ordinary = evaluateOrdinary(request,a0,centerError,request.coefficientAtol/3,species,weights)
  else:
    for op in 0..<count:
      result.ordinary.add OrdinaryRows(raw: newSeq[float64](nt),constantIndicator: newSeq[float64](nt))
  let nodes = constantModeNodes(request.times)
  var nodeRequest = request
  nodeRequest.times = nodes
  var jets: seq[CenterJets]
  timed "constant mode/jets":
    let nodeTrees = treeCoefficients(nodeRequest)
    var nodeA0 = newSeq[float64](count*nodes.len)
    for op, row in nodeTrees:
      for t, value in row: nodeA0[op*nodes.len+t] = value
    discard evaluateCenter(nodeRequest,seaPlan,nodeA0,centerAllowance,addr jets)
  var setup: CmSetup
  var scales = (0.0,0.0)
  if settings.cut:
    timed "constant mode/cut scales":
      let found = cutScales(request.extents,request.gaugeC1,request.useGpu,request.workers)
      scales = (found.k,found.fp)
  timed "constant mode/tables":
    setup = constantModeSetup(request,nodes,jetsFromCenter(jets,nodes.len),sea,seaPlan,settings.cut,scales)
  timed "constant mode/integral":
    result.integral = constantModeIntegral(setup,settings)
  timed "matching":
    let gauge = gaugeMatchingConstant(request.gaugeC1,request.useGpu)
    let seaConstant = if copies == 0: 0.0 else: seaMatchingConstant()
    result.matching = latticeMatching(gauge,seaConstant,request.aMu,copies)
    result.continuum = continuumMatching(request)
  var volume = 1.0
  for n in request.extents: volume *= float64(n)
  var raws: seq[seq[float64]]
  for row in result.ordinary: raws.add row.raw
  result.rows = constantModeRows(request.times,result.integral,result.trees,raws,result.matching,
                                 result.continuum,volume)

proc checkConstantMode(request: LoopRequest; settings: ConstantModeSettings;
                       samples: seq[float64]): JsonNode =
  ## Debug path: the per-sample terms of the constant-mode integrand at given samples
  ## (72 values each: re and im of C_0..C_3 in root units C = ℓc, row major), at the
  ## requested times, with the jets used. Every sample is evaluated, inside the domain or not.
  if request.flowC1 != 0:
    raise newException(LoopNumericalError,"the constant-mode normalization requires Wilson flow")
  var species: seq[NativeSeaSpecies]
  for s in request.sea:
    species.add NativeSeaSpecies(mass: s.mass,power: s.multiplicity.int64,twist: s.twists)
  var sea: typeof(prepareHISQSea(request.extents,species))
  var projection: CenterProjection
  if species.len > 0:
    sea = prepareHISQSea(request.extents,species)
    projection = centerProjection(request.extents,species,sea.weights)
  let seaPlan = if sea != nil: addr projection else: nil
  let nodes = constantModeNodes(request.times)
  var nodeRequest = request
  nodeRequest.times = nodes
  var jets: seq[CenterJets]
  discard evaluateCenter(nodeRequest,seaPlan,[],0.0,addr jets)
  let cm = jetsFromCenter(jets,nodes.len)
  let setup = constantModeSetup(request,nodes,cm,sea,seaPlan,settings.cut)
  var buffer = samples
  let count = samples.len div 72
  let t = sampleTerms(setup,buffer,count,settings.fixedStep,settings.kappa,always = true)
  result = %*{"nodes": nodes, "inside": t.inside, "log_j": t.logJ, "action": t.action,
    "lambda_k": t.lambdaK, "lambda_fp": t.lambdaFP, "cut": t.cut, "cut_comparison": t.cutComparison,
    "cut_scales": [setup.gammaK, setup.gammaFP],
    "log_haar": t.logHaar, "roots": t.roots, "weight_mass": t.weightMass, "weight_gram": t.weightGram,
    "weight_plane": t.weightPlane, "sea": t.sea, "energy": t.energy, "energy_plane": t.energyPlane,
    "classical": t.classical, "root_log_error": t.rootLogError, "root_trace_error": t.rootTraceError,
    "jets": {"omega": cm.omega, "weight_a": cm.weightA, "weight_b": cm.weightB,
      "weight_planes": cm.weightPlanes, "energy_mass": cm.energyMass, "energy_a": cm.energyA,
      "energy_b": cm.energyB, "energy_planes": cm.energyPlanes}}

proc reject(message: string) {.noreturn.} =
  raise newException(LoopNumericalError,message)

proc number(node: JsonNode; name: string): float64 =
  if node == nil or node.kind notin {JInt,JFloat}: reject("one-loop request requires a number for " & name)
  result = node.getFloat()
  if result.classify in {fcNan,fcInf,fcNegInf}: reject("one-loop request requires a finite " & name)

proc list(node: JsonNode; name: string): JsonNode =
  if node == nil or node.kind != JArray: reject("one-loop request requires an array for " & name)
  node

proc numbers(node: JsonNode; name: string): seq[float64] =
  for value in list(node,name): result.add number(value,name)

proc flag(node: JsonNode; name: string): bool =
  if node == nil: return false
  if node.kind != JBool: reject("one-loop request requires true or false for " & name)
  node.getBool()

proc decode(input: JsonNode): LoopRequest =
  let shape = list(input{"extents"},"extents")
  if shape.len != 4: reject("one-loop geometry requires four extents")
  for i in 0..3:
    if shape[i].kind != JInt or shape[i].getBiggestInt() < 1 or shape[i].getBiggestInt() > high(int32):
      reject("one-loop geometry requires positive integer extents in the native index range")
    result.extents[i] = shape[i].getInt()
  result.times = numbers(input{"times"},"times")
  if result.times.len == 0: reject("missing one-loop observables or flow times")
  for age in result.times:
    if age <= 0: reject("one-loop flow times must be finite and positive")
  for mark in list(input{"observables"},"observables"):
    if mark.kind != JString: reject("unsupported one-loop observable")
    case mark.getStr()
    of "p": result.observables.add energyPlaquette
    of "s": result.observables.add energySymanzik
    of "c": result.observables.add energyClover
    else: reject("unsupported one-loop observable")
  if result.observables.len == 0: reject("missing one-loop observables or flow times")
  result.gaugeC1 = number(input{"gauge"},"gauge")
  result.flowC1 = number(input{"flow"},"flow")
  result.aMu = if input.hasKey("a_mu"): number(input["a_mu"],"a_mu") else: 1.0
  result.coefficientAtol =
    if input.hasKey("coefficient_atol"): number(input["coefficient_atol"],"coefficient_atol") else: 0.0
  result.stratifiedCubics = flag(input{"stratified_cubics"},"stratified_cubics")
  result.useGpu = flag(input{"gpu"},"gpu")
  result.workers = input{"workers"}.getInt(1)
  if input.hasKey("sea"):
    for value in list(input["sea"],"sea"):
      if value.kind != JObject: reject("each HISQ determinant requires mass, twists and multiplicity")
      let copies = value{"multiplicity"}
      if copies == nil or copies.kind != JInt: reject("HISQ determinant multiplicity must be an integer")
      var spec = SeaSpecies(mass: number(value{"mass"},"sea mass"),multiplicity: copies.getInt())
      let twists = numbers(value{"twists"},"sea twists")
      if twists.len != 4: reject("HISQ boundary condition requires four twists")
      for i in 0..3: spec.twists[i] = twists[i]
      result.sea.add spec

proc constantModeSettings(node: JsonNode; gaugeC1: float64): ConstantModeSettings =
  ## {"couplings": [g, ...] or "betas": [β, ...], "points": 2^m per replicate, "replicates": R,
  ##  "flow_step": fixed step (optional), "flow_kappa": adaptive step parameter (optional),
  ##  "cut": the cut χ of CUT.md (default true)}. A bare coupling β of the SU(3) gauge action
  ##  with rectangle coefficient c1 gives g0² = 6(1 − 8c1)/β.
  if node.kind != JObject: reject("the constant-mode request requires an object")
  if node.hasKey("betas"):
    if node.hasKey("couplings"): reject("the constant-mode request takes couplings or betas, not both")
    for beta in numbers(node["betas"],"constant-mode betas"):
      if not (beta > 0): reject("constant-mode betas must be positive")
      let g2 = 6*(1-8*gaugeC1)/beta
      if not (g2 > 0): reject("the gauge action has no positive bare coupling at this beta")
      result.couplings.add sqrt(g2)
  else:
    result.couplings = numbers(node{"couplings"},"constant-mode couplings")
  if result.couplings.len == 0: reject("the constant-mode request requires couplings")
  for g in result.couplings:
    if g <= 0: reject("constant-mode couplings must be positive")
  result.points = 4096
  result.replicates = 16
  result.ordinary = flag(node{"ordinary"},"ordinary") or not node.hasKey("ordinary")
  result.kappa = 0.04
  if node.hasKey("points"):
    if node["points"].kind != JInt: reject("constant-mode points must be an integer")
    result.points = node["points"].getInt()
  if node.hasKey("replicates"):
    if node["replicates"].kind != JInt: reject("constant-mode replicates must be an integer")
    result.replicates = node["replicates"].getInt()
  if node.hasKey("first_replicate"):
    if node["first_replicate"].kind != JInt or node["first_replicate"].getInt() < 0:
      reject("constant-mode first_replicate must be a nonnegative integer")
    result.firstReplicate = node["first_replicate"].getInt()
  result.cut = flag(node{"cut"},"cut") or not node.hasKey("cut")
  if node.hasKey("flow_step"): result.fixedStep = number(node["flow_step"],"flow_step")
  if node.hasKey("flow_kappa"): result.kappa = number(node["flow_kappa"],"flow_kappa")
  if result.fixedStep < 0 or not (result.kappa > 0):
    reject("constant-mode flow steps must be positive")

proc encodeConstantMode(r: ConstantModeResult): JsonNode =
  result = newJArray()
  let integral = r.integral
  let nn = integral.nodes.len
  let ng = integral.couplings.len
  let reps = integral.leaveOut.len
  for op, rows in r.rows:
    var nodeY = newJArray()
    var nodeComparison = newJArray()
    var nodeDifferenceError = newJArray()
    for g in 0..<ng:
      let span = (op*ng+g)*nn..<(op*ng+g+1)*nn
      nodeY.add %integral.y[span]
      nodeComparison.add %integral.yComparison[span]
      # jackknife error of y(comparison cut) − y(reference cut) at the nodes
      var errors = newSeq[float64](nn)
      for k in 0..<nn:
        let at = (op*ng+g)*nn+k
        var mean = 0.0
        for rr in 0..<reps: mean += (integral.leaveOutComparison[rr][at]-integral.leaveOut[rr][at])/float64(reps)
        var ss = 0.0
        for rr in 0..<reps:
          let d = integral.leaveOutComparison[rr][at]-integral.leaveOut[rr][at]-mean
          ss += d*d
        errors[k] = sqrt(float64(reps-1)/float64(reps)*ss)
      nodeDifferenceError.add %errors
    result.add %*{"tree": r.trees[op], "constant_mode": {
      "couplings": rows.couplings, "normalization": rows.normalization, "y": rows.y,
      "replicates": rows.replicates, "time_interpolation": rows.interpolation, "cut": rows.cut,
      "cut_applied": integral.cut, "cut_scales": [integral.gammaK, integral.gammaFP],
      "cut_reduced": [integral.cutReference, integral.cutComparison],
      "cut_smallest": [integral.smallestK, integral.smallestFP],
      "interpolated": rows.interpolated, "nodes": integral.nodes, "node_y": nodeY,
      "node_y_comparison": nodeComparison, "node_cut_difference_error": nodeDifferenceError,
      "ordinary": r.ordinary[op].raw, "ordinary_indicator": r.ordinary[op].constantIndicator,
      "ordinary_gauge_replicates": r.ordinary[op].bosonicReplicates,
      "ordinary_sea_replicates": r.ordinary[op].seaReplicates,
      "ordinary_stratum_counts": r.ordinary[op].stratumCounts,
      "ordinary_local_time_bound": r.ordinary[op].localTimeBound,
      "ordinary_sea_time_bound": r.ordinary[op].seaTimeBound,
      "ordinary_action_square_time_bound": r.ordinary[op].actionSquareTimeBound,
      "continuum": r.continuum, "lattice_matching": r.matching,
      "points": integral.points, "hexagon": integral.hexagon, "inside": integral.inside,
      "unconverged": integral.unconverged, "max_flow_steps": integral.maxSteps,
      "root_log_error": integral.rootLogError, "root_trace_error": integral.rootTraceError,
      "ordinary_included": r.ordinaryIncluded}}

proc normalization(input: JsonNode): JsonNode =
  if input.kind != JObject: reject("one-loop request must be a JSON object")
  if input.hasKey("rows") or input.hasKey("u"):
    reject("the measured-coupling divisor has been retired; use exact constant modes")
  if input.hasKey("constant_mode"):
    if flag(input{"tree_only"},"tree_only"): reject("choose tree-only or exact constant modes")
    let request = decode(input)
    for i, observable in request.observables:
      for earlier in 0..<i:
        if request.observables[earlier] == observable:
          reject("one-loop request lists an observable more than once")
    let options = input["constant_mode"]
    if options.kind == JObject and options.hasKey("check_sampler"):
      let settings = constantModeSettings(options,request.gaugeC1)
      let drawn = drawSamples(request.extents,settings.couplings,settings.firstReplicate,
                              options["check_sampler"].getInt())
      return %*{"samples": drawn.samples, "logq": drawn.logq, "hexagon": drawn.hexagon}
    if options.kind == JObject and options.hasKey("check_cut"):
      # λ_K and λ_FP of given samples (root units) and the cut scales of the geometry
      var samples: seq[float64]
      for row in list(options["check_cut"],"check_cut"):
        let values = numbers(row,"check_cut")
        if values.len != 72: reject("each constant-mode check sample requires 72 numbers")
        samples.add values
      var volume = 1.0
      var quanta: array[4,float64]
      for mu in 0..3:
        volume *= float64(request.extents[mu])
        quanta[mu] = 2*PI/float64(request.extents[mu])
      let lam = evaluateCut(samples,samples.len div 72,sqrt(sqrt(volume)),request.gaugeC1,quanta,
                            request.useGpu,request.workers)
      let scales = cutScales(request.extents,request.gaugeC1,request.useGpu,request.workers)
      return %*{"lambda": lam, "cut_scales": [scales.k, scales.fp]}
    if options.kind == JObject and options.hasKey("check_samples"):
      var samples: seq[float64]
      for row in list(options["check_samples"],"check_samples"):
        let values = numbers(row,"check_samples")
        if values.len != 72: reject("each constant-mode check sample requires 72 numbers")
        samples.add values
      return checkConstantMode(request,constantModeSettings(options,request.gaugeC1),samples)
    result = encodeConstantMode(evaluateConstantMode(request,constantModeSettings(options,request.gaugeC1)))
    if flag(input{"profile"},"profile") and result.len > 0:
      var stages = newJObject()
      for (label, seconds) in stageSeconds:
        stages[label] = %(stages{label}.getFloat(0.0)+seconds)
      result[0]["profile"] = stages
    return
  elif flag(input{"tree_only"},"tree_only"):
    result = newJArray()
    for tree in treeCoefficients(decode(input)): result.add %*{"tree": tree}
  else:
    reject("one-loop normalization requires exact constant modes at the bare coupling")


var response {.threadvar.}: string

proc fv_one_loop_normalization*(input: cstring; output: ptr cstring; length: ptr int64;
    error: cstring; capacity: cint): cint {.cdecl,exportc,dynlib.} =
  ## The entry point of the calculation. Input and output are JSON documents.
  ## The output stays valid until the calling thread enters this function again.
  if input == nil or output == nil or length == nil: return 1
  output[] = nil
  length[] = 0
  try:
    response = $normalization(parseJson($input))
    output[] = response.cstring
    length[] = response.len.int64
  except Exception as exc:
    # Defects are reported like other failures. Nothing may unwind into the caller.
    if error != nil and capacity > 0:
      let bytes = min(exc.msg.len,int(capacity)-1)
      if bytes > 0: copyMem(error,unsafeAddr exc.msg[0],bytes)
      cast[ptr UncheckedArray[char]](error)[bytes] = '\0'
    return 1
  0

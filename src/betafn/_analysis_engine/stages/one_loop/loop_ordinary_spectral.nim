## Finite ordinary single-momentum terms for rectangular gauge actions and
## gradient flows. Continuum and compact pieces are outside this module.
## Uses the log-Landau diagrams and local Wick forms in A/GENERAL_COEFFICIENTS.md.
import std/[complex, math, tables]
import fv_tree_local, loop_ordinary_fft_cpu, loop_ordinary_grid, loop_ordinary_vertices
import loop_request
when defined(gfrgHip):
  import gfrg_hip, loop_ordinary_fft_gpu

type
  Matrix = array[16, float64]
  Three = array[3, float64]
  RealBuffer = ptr UncheckedArray[float64]
  IntBuffer = ptr UncheckedArray[cint]
  SpectralMode {.bycopy.} = object
    p, half: AxisValues
    frame, energy: Matrix
    rate, propagator: Three
    norm: float64
  FormEntry = tuple[first, second: int, weight: float64]
  SpectralWick = object
    features: seq[Feature]
    forms: array[3, seq[FormEntry]]
  SpectralGrid = object
    shape: MomentumIndex
    extent: array[4, int]
    modes: seq[SpectralMode]
    commuting: bool
    ghost: seq[Matrix]
    contact: AxisValues
    wick: SpectralWick
    fourier: OrdinaryFourier
    when defined(gfrgHip):
      device: ptr CubicDevice

proc expm1(x: float64): float64 {.importc, header: "<math.h>", raises: [].}

proc spectralWick(gauge, flow, energy: float64; clover: bool): SpectralWick =
  let vertices = sharedVertexStencils()
  var cells: Table[Feature,int]
  for i, c in [energy,gauge,flow]:
    for pair, weight in quarticOperator(vertices[], c, i == 0 and clover):
      if weight == 0: continue
      let first = cells.mgetOrPut(pair[0],cells.len)
      if first == result.features.len: result.features.add pair[0]
      let second = cells.mgetOrPut(pair[1],cells.len)
      if second == result.features.len: result.features.add pair[1]
      result.forms[i].add (first,second,weight)

proc transverse(half: AxisValues; norm: float64): Matrix =
  var direction: AxisValues
  let factor = 1/sqrt(norm)
  for i, value in half: direction[i] = factor*value
  direction[3] += (if direction[3] < 0: -1.0 else: 1.0)
  var length = 0.0
  for value in direction: length += value*value
  for i in 0..3:
    for j in 0..3:
      result[4*i+j] = float64(ord(i == j))-2*direction[i]*direction[j]/length

proc pullback(frame, matrix: Matrix): Matrix =
  let right = multiply(matrix,frame)
  for i in 0..3:
    for j in 0..3:
      for k in 0..3: result[4*i+j] += frame[4*k+i]*right[4*k+j]

proc rotateTransverse(frame: var Matrix; kernel: Matrix): Three =
  var matrix = pullback(frame,kernel)
  let scale = max(abs(matrix[0]),max(abs(matrix[5]),abs(matrix[10])))
  for _ in 0..<64:
    var p,q: int
    var residual = 0.0
    for a in 0..1:
      for b in a+1..2:
        if abs(matrix[4*a+b]) > residual:
          p = a
          q = b
          residual = abs(matrix[4*a+b])
    if residual <= 4e-16*scale: break
    let delta = (matrix[4*q+q]-matrix[4*p+p])/(2*matrix[4*p+q])
    let tanAngle = (if delta < 0: -1.0 else: 1.0)/(abs(delta)+hypot(1,delta))
    let cosine = 1/hypot(1,tanAngle)
    let sine = cosine*tanAngle
    matrix[4*p+p] -= tanAngle*matrix[4*p+q]
    matrix[4*q+q] += tanAngle*matrix[4*p+q]
    matrix[4*p+q] = 0
    matrix[4*q+p] = 0
    for k in 0..3:
      if k < 3 and k != p and k != q:
        let a = matrix[4*k+p]
        let b = matrix[4*k+q]
        matrix[4*k+p] = cosine*a-sine*b
        matrix[4*k+q] = sine*a+cosine*b
        matrix[4*p+k] = matrix[4*k+p]
        matrix[4*q+k] = matrix[4*k+q]
      let a = frame[4*k+p]
      let b = frame[4*k+q]
      frame[4*k+p] = cosine*a-sine*b
      frame[4*k+q] = sine*a+cosine*b
  [matrix[0],matrix[5],matrix[10]]

proc inverse(grid: SpectralGrid; row: var openArray[Complex64]) =
  when defined(gfrgHip):
    if grid.device != nil:
      inverseCubicDevice(grid.device,row,1)
      return
  inverseFourier(grid.fourier,row)

proc forward(grid: SpectralGrid; row: var openArray[Complex64]) =
  for value in row.mitems: value.im = -value.im
  inverse(grid,row)
  let length = float64(row.len)
  for value in row.mitems:
    value.re *= length
    value.im *= -length

proc ghostInsertions(grid: var SpectralGrid) =
  let volume = grid.modes.len
  grid.ghost.setLen(volume)
  var reverse = newSeq[int](volume)
  var cosine = newSeq[AxisValues](volume)
  for p, mode in grid.modes:
    var address = 0
    for a, n in grid.shape:
      let k = p div grid.extent[a] mod n
      address += ((n-k) mod n)*grid.extent[a]
      cosine[p][a] = cos(mode.p[a]/2)
      if p != 0:
        grid.contact[a] -= 2*(mode.half[a]^2/mode.norm)/float64(volume)
    reverse[p] = address
  var left, right, phases = newSeq[Complex64](volume)
  for a in 0..3:
    for b in 0..3:
      for p, mode in grid.modes:
        let phase = (mode.p[a]+mode.p[b])/2
        phases[p] = complex(cos(phase),sin(phase))
        if p != 0:
          left[reverse[p]] = phases[p]*(cosine[p][a]*mode.half[b]/mode.norm)
          right[p] = conjugate(phases[p])*(mode.half[a]*cosine[p][b]/mode.norm)
        else:
          left[0] = complex(0.0,0.0)
          right[0] = complex(0.0,0.0)
      forward(grid,left)
      forward(grid,right)
      for p in 0..<volume: left[p] *= right[p]
      inverse(grid,left)
      for p in 0..<volume:
        grid.ghost[p][4*a+b] = -12*(phases[p]*left[p]).re/float64(volume)

proc prepare(grid: var SpectralGrid; shape: MomentumIndex; gauge, flow, energy: float64;
             clover, gpu: bool) =
  let geometry = foldedOrdinaryGrid(shape)
  grid.shape = shape
  grid.commuting = flow == 0 or not clover
  grid.wick = spectralWick(gauge,flow,energy,clover)
  grid.fourier = ordinaryFourier(shape)
  when defined(gfrgHip):
    if gpu and geometry.volume >= 256:
      grid.device = createCubicDevice(shape)
  var stride = 1
  for a in countdown(3,0):
    grid.extent[a] = stride
    stride *= shape[a]
  grid.modes.setLen(geometry.volume)
  for p in 0..<grid.modes.len:
    var mode: SpectralMode
    for a, n in shape:
      let k = p div grid.extent[a] mod n
      mode.p[a] = (2*PI/float64(n))*float64(k)
      mode.half[a] = 2*sin(mode.p[a]/2)
      mode.norm += mode.half[a]^2
    if p != 0:
      mode.frame = transverse(mode.half,mode.norm)
      # All planar rectangle Hessians share a transverse eigenbasis. Using
      # a fixed nonzero rectangle coefficient to construct it keeps the
      # eigenvectors resolvable when the requested action or flow approaches
      # the degenerate Wilson operator.
      discard rotateTransverse(mode.frame,energyKernel(mode.half,mode.p,-1.0/12,false))
      let flowKernel = pullback(mode.frame,energyKernel(mode.half,mode.p,flow,false))
      let action = pullback(mode.frame,energyKernel(mode.half,mode.p,gauge,false))
      mode.energy = pullback(mode.frame,energyKernel(mode.half,mode.p,energy,clover))
      for a in 0..2:
        mode.rate[a] = flowKernel[5*a]
        if mode.rate[a] <= 0 or action[5*a] <= 0:
          raise newException(LoopNumericalError, "ordinary spectral kernel lost transverse positivity")
        mode.propagator[a] = 1/action[5*a]
        if not clover:
          for b in 0..2:
            if b != a: mode.energy[4*a+b] = 0
      for i in 0..3:
        mode.energy[4*i+3] = 0
        mode.energy[12+i] = 0
    else:
      for i in 0..3: mode.frame[5*i] = 1
    grid.modes[p] = mode
  ghostInsertions(grid)

func lift(frame, matrix: Matrix): Matrix =
  let left = multiply(frame,matrix)
  for i in 0..3:
    for j in 0..3:
      for k in 0..2: result[4*i+j] += left[4*i+k]*frame[4*j+k]

func phase(mode: SpectralMode; feature: Feature): float64 =
  var position = 0.0
  for axis, shift in feature.offset: position += float64(shift)*mode.p[axis]/2
  cos(position)

proc addFeatures(cell: var openArray[float64]; features: openArray[Feature]; mode: SpectralMode;
                 matrix: Matrix) =
  for i, feature in features:
    let a = feature.a
    let b = feature.b
    cell[i] += phase(mode,feature)*(matrix[4*a+b]+matrix[4*b+a])/2

proc contract(form: openArray[FormEntry]; left, right: openArray[float64]): float64 =
  for (a,b,weight) in form:
    result += weight*(left[a]*right[b]+left[b]*right[a])/2

proc singleTerms(grid: SpectralGrid; ages: openArray[float64]; output: RealBuffer) =
  let nf = grid.wick.features.len
  let volume = float64(grid.modes.len)
  var initial = newSeq[float64](nf)
  for p in 1..<grid.modes.len:
    let mode = grid.modes[p]
    var unflowed: Matrix
    for a, d in mode.propagator: unflowed[5*a] = d
    initial.addFeatures(grid.wick.features,mode,lift(mode.frame,unflowed))
  for t, time in ages:
    var flowed, weight, exterior, integrated = newSeq[float64](nf)
    var diagA, diagB, diagC, diagD: AxisValues
    var bubble, contact, haar = 0.0
    for p in 1..<grid.modes.len:
      let mode = grid.modes[p]
      var d, w, a, b, c, dRate: Matrix
      var cross: Three
      for i, rate in mode.rate:
        let heat = exp(-time*rate)
        cross[i] = mode.propagator[i]*heat
        d[5*i] = cross[i]*heat
        if grid.commuting:
          b[5*i] = mode.propagator[i]*(-expm1(-2*time*rate))/(2*rate)
          dRate[5*i] = rate*b[5*i]
      for i in 0..2:
        for j in 0..2:
          let index = 4*i+j
          w[index] = cross[i]*cross[j]*mode.energy[index]
          if grid.commuting:
            a[index] = mode.energy[index]*d[5*j]
            c[index] = mode.rate[j]*a[index]
      let cartesian = lift(mode.frame,w)
      flowed.addFeatures(grid.wick.features,mode,lift(mode.frame,d))
      weight.addFeatures(grid.wick.features,mode,cartesian)
      for i in 0..3:
        contact += cartesian[5*i]*grid.contact[i]
        haar -= cartesian[5*i]
        for j in 0..3: bubble += cartesian[4*i+j]*grid.ghost[p][4*j+i]
      if grid.commuting:
        let ea = lift(mode.frame,a)
        let ie = lift(mode.frame,b)
        let rateExternal = lift(mode.frame,c)
        exterior.addFeatures(grid.wick.features,mode,ea)
        integrated.addFeatures(grid.wick.features,mode,ie)
        for i in 0..3:
          diagA[i] += ea[5*i]
          diagB[i] += ie[5*i]
          diagC[i] += rateExternal[5*i]
          for k in 0..2:
            let u = mode.frame[4*i+k]^2
            diagD[i] += u*dRate[5*k]
    let row = 13*t
    let scale = time*time/volume
    output[row] = scale*contract(grid.wick.forms[0],flowed,flowed)/volume
    output[row+1] = -2*scale*contract(grid.wick.forms[1],weight,initial)/volume
    if grid.commuting:
      output[row+2] = -4*scale*contract(grid.wick.forms[2],exterior,integrated)/volume
      for a in 0..3:
        output[row+3] += 2*scale*(diagA[a]*diagD[a]-diagC[a]*diagB[a])/volume
    output[row+10] = scale*bubble
    output[row+11] = scale*contact
    output[row+12] = scale*haar

include loop_ordinary_spectral_pairs

proc evaluateSpectral(shape: IntBuffer; times: RealBuffer; count: cint;
    gauge, flow, energy: float64; clover, gpu: cint; output: RealBuffer;
    error: cstring; capacity: cint; full: bool): cint =
  try:
    if count < 1 or gauge >= 0.125 or flow >= 0.125 or
       gauge.classify in {fcNan,fcInf,fcNegInf} or flow.classify in {fcNan,fcInf,fcNegInf} or
       energy.classify in {fcNan,fcInf,fcNegInf}:
      raise newException(LoopNumericalError, "invalid ordinary rectangular-flow request")
    for i in 0..<int(count):
      if times[i] <= 0 or times[i].classify in {fcNan,fcInf,fcNegInf}:
        raise newException(LoopNumericalError, "ordinary diagrams require positive finite times")
    var extents: MomentumIndex
    for i in 0..3: extents[i] = int(shape[i])
    var grid: SpectralGrid
    when defined(gfrgHip):
      defer: destroyCubicDevice(grid.device)
    prepare(grid,extents,gauge,flow,energy,clover != 0,gpu != 0)
    for t in 0..<13*int(count): output[t] = 0
    singleTerms(grid,times.toOpenArray(0,int(count)-1),output)
    if full:
      pairTerms(grid,gauge,flow,energy,clover != 0,times.toOpenArray(0,int(count)-1),output,gpu != 0)
  except CatchableError as exc:
    if error != nil and capacity > 0:
      let dest = cast[ptr UncheckedArray[char]](error)
      let count = min(exc.msg.len, int(capacity)-1)
      for i in 0..<count: dest[i] = exc.msg[i]
      dest[count] = '\0'
    result = 1

proc fv_loop_ordinary_full_spectral*(shape: IntBuffer; times: RealBuffer; count: cint;
    gauge, flow, energy: float64; clover, gpu: cint; output: RealBuffer;
    error: cstring; capacity: cint): cint =
  evaluateSpectral(shape,times,count,gauge,flow,energy,clover,gpu,output,error,capacity,true)

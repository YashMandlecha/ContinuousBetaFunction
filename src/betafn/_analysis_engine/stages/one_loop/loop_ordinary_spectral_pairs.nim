## Ordered-pair terms for a rectangular flow. Included in the exact
## spectral request so the transformed propagators and vertices are shared.
type
  TriangleVertex = array[64, float64]
  InsertionMarks {.bycopy.} = object
    contact, metric: array[27,float64]
  SpectralPair {.bycopy.} = object
    p, q, r: SpectralMode
    vg, vf, ve: TriangleVertex
    insertion: InsertionMarks
    multiplicity: float64
    mixed: bool

when not declared(hippoHostDeviceInline):
  {.pragma: hippoHostDeviceInline, inline.}
proc pairMin(a,b: float64): float64 {.importc: "fmin", header: "<math.h>", raises: [].}
proc pairMax(a,b: float64): float64 {.importc: "fmax", header: "<math.h>", raises: [].}
proc pairAbs(a: float64): float64 {.importc: "fabs", header: "<math.h>", raises: [].}
proc pairExp(a: float64): float64 {.importc: "exp", header: "<math.h>", raises: [].}

{.push checks: off, stackTrace: off, lineTrace: off.}
proc firstHeat(a,b,time: float64): float64 {.hippoHostDeviceInline.} =
  let width = pairAbs(a-b)*time
  let weight = if width == 0: 1.0 else: -expm1(-width)/width
  time*pairExp(-pairMin(a,b)*time)*weight

proc secondHeat(a,b,c,time: float64): float64 {.hippoHostDeviceInline.} =
  let low = pairMin(a,pairMin(b,c))
  let high = pairMax(a,pairMax(b,c))
  let middle = pairMax(pairMin(a,b),pairMin(pairMax(a,b),c))
  let x = (middle-low)*time
  let y = (high-low)*time
  var value = 0.5
  if y >= 0.5:
    let averageX = if x == 0: 1.0 else: -expm1(-x)/x
    let width = y-x
    let averageY = if width == 0: 1.0 else: -expm1(-width)/width
    value = (averageX-pairExp(-x)*averageY)/y
  else:
    var homogeneous, highPower = 1.0
    var coefficient = 0.5
    for degree in 1..14:
      highPower = highPower*y
      homogeneous = x*homogeneous+highPower
      coefficient = coefficient/(-float64(degree+2))
      value = value+coefficient*homogeneous
  result = time*time*pairExp(-low*time)*value
{.pop.}

iterator stabilizer(grid: SpectralGrid; fixed: MomentumIndex): tuple[mode: MomentumIndex, mass: int] =
  var previous, group, width: MomentumIndex
  var reflected: array[4,bool]
  for a, n in grid.shape:
    reflected[a] = (2*fixed[a]) mod n == 0
    width[a] = if reflected[a]: n div 2+1 else: n
    previous[a] = -1
    group[a] = a
    for b in 0..<a:
      if n == grid.shape[b] and fixed[a] == fixed[b]:
        previous[a] = b
        group[a] = group[b]
  var q: MomentumIndex
  var axis = 3
  while axis >= 0:
    inc q[axis]
    if q[axis] == width[axis]:
      dec axis
      continue
    while axis < 3:
      inc axis
      q[axis] = if previous[axis] < 0: 0 else: q[previous[axis]]
    var counts, repeated: MomentumIndex
    var weight = 1
    for a, i in q:
      if reflected[a] and i != 0 and 2*i != grid.shape[a]: weight *= 2
      inc counts[group[a]]
      weight *= counts[group[a]]
      repeated[a] = 1
      if previous[a] >= 0 and i == q[previous[a]]: repeated[a] += repeated[previous[a]]
    for a in 0..3: weight = weight div repeated[a]
    yield (q,weight)

func address(grid: SpectralGrid; index: MomentumIndex): int =
  for a,i in index: result += i*grid.extent[a]

proc intoFrame(symbol: TriangleVertex; p,q,r: SpectralMode): TriangleVertex =
  var left, middle: TriangleVertex
  for a in 0..3:
    for b in 0..3:
      for c in 0..3:
        let cell = 16*a+4*b+c
        for i in 0..3: left[cell] += r.frame[4*i+a]*symbol[16*i+4*b+c]
  for a in 0..3:
    for b in 0..3:
      for c in 0..3:
        let cell = 16*a+4*b+c
        for i in 0..3: middle[cell] += p.frame[4*i+b]*left[16*a+4*i+c]
  for a in 0..3:
    for b in 0..3:
      for c in 0..3:
        let cell = 16*a+4*b+c
        for i in 0..3: result[cell] += q.frame[4*i+c]*middle[16*a+4*b+i]

proc triangleSymbols(stencil: PlanarStencil; grid: SpectralGrid; p,q: MomentumIndex;
                     profile, phases: var seq[float64]): array[3,TriangleVertex] =
  let count = stencil.profileCount
  for a, n in grid.shape:
    let scale = PI/float64(n)
    stencil.axisProfiles(scale*float64(p[a]), scale*float64(q[a]), phases,
                         profile.toOpenArray(a*count,(a+1)*count-1))
  for j in countup(0,stencil.terms.high,6):
    let slot = int(stencil.terms[j])
    let left = int(stencil.terms[j+1])*count+int(stencil.terms[j+3])
    let right = int(stencil.terms[j+2])*count+int(stencil.terms[j+4])
    result[slot div 64][slot mod 64] += float64(stencil.terms[j+5])*profile[left]*profile[right]
  for row in result.mitems:
    for i,value in row.mpairs:
      let output = i div 16
      let sign = if p[output]+q[output] >= grid.shape[output]: -1.0 else: 1.0
      value *= sign/float64(cubicUnits)

func weighted(symbols: array[3,TriangleVertex]; c: float64; clover: bool): TriangleVertex =
  if clover: return symbols[2]
  for i in 0..<64: result[i] = symbols[0][i]-12*c*(symbols[1][i]-symbols[0][i])

proc insertionMarks(grid: SpectralGrid; p,q: SpectralMode): InsertionMarks =
  let n = grid.wick.features.len
  var exterior = newSeq[float64](9*n)
  var interior = newSeq[float64](3*n)
  for i, feature in grid.wick.features:
    let a = feature.a
    let b = feature.b
    let pPhase = phase(p,feature)
    let qPhase = phase(q,feature)
    for k in 0..2:
      for l in 0..2:
        exterior[(3*k+l)*n+i] = pPhase*(p.frame[4*a+k]*p.frame[4*b+l]+
                                       p.frame[4*a+l]*p.frame[4*b+k])/2
      interior[k*n+i] = qPhase*q.propagator[k]*q.frame[4*a+k]*q.frame[4*b+k]
  for a in 0..2:
    for b in 0..2:
      let pRow = (3*a+b)*n
      for c in 0..2:
        let cell = (3*a+b)*3+c
        let qRow = c*n
        result.contact[cell] = -4*contract(grid.wick.forms[2],
          exterior.toOpenArray(pRow,pRow+n-1),interior.toOpenArray(qRow,qRow+n-1))
        for mu in 0..3:
          result.metric[cell] += p.frame[4*mu+a]*p.frame[4*mu+b]*q.frame[4*mu+c]^2
        result.metric[cell] *= 2*(q.rate[c]-p.rate[b])*q.propagator[c]

{.push checks: off, stackTrace: off, lineTrace: off.}
proc pairTime(pair: ptr SpectralPair; time: float64; rows: ptr UncheckedArray[float64]) {.hippoHostDeviceInline.} =
  template p: untyped = pair.p
  template q: untyped = pair.q
  template r: untyped = pair.r
  template vg: untyped = pair.vg
  template vf: untyped = pair.vf
  template ve: untyped = pair.ve
  var z {.noinit.}: AxisValues
  for a in 0..2: z[a] = r.rate[a]
  z[3] = 0.0
  for i in 0..7: rows[i] = 0
  var dampR {.noinit.}: Three
  for a, d in r.propagator: dampR[a] = d*pairExp(-time*z[a])
  for b,x in p.rate:
    for c,y in q.rate:
      let mass = p.propagator[b]*q.propagator[c]
      let incoming = x+y
      let damping = pairExp(-time*incoming)
      var response {.noinit.}: AxisValues
      for a, rate in z: response[a] = vf[16*a+4*b+c]*firstHeat(rate,incoming,time)
      for a in 0..3:
        let index = 16*a+4*b+c
        if a < 3:
          rows[3] = rows[3]-4*mass*damping*dampR[a]*ve[index]*vg[index]
        rows[5] = rows[5]-12*mass*damping*ve[index]*response[a]
        for j in 0..2:
          let other = 16*j+4*b+c
          let energy = r.energy[4*j+a]
          rows[4] = rows[4]+12*mass*dampR[j]*energy*response[a]*vg[other]
          rows[6] = rows[6]+6*mass*energy*response[a]*response[j]
          if a < 3:
            rows[2] = rows[2]+6*mass*dampR[a]*dampR[j]*energy*vg[index]*vg[other]
  for a,xOut in p.rate:
    for b,xIn in p.rate:
      let exterior = 24*p.energy[4*a+b]*p.propagator[b]*pairExp(-time*xIn)
      for j,y in q.rate:
        for i,rate in z:
          let vertex = vf[16*i+4*a+j]*vf[16*i+4*b+j]
          rows[7] = rows[7]+exterior*q.propagator[j]*vertex*
                           secondHeat(xOut,rate+y,xIn+2*y,time)
      if pair.mixed:
        let base = exterior/24
        for c,y in q.rate:
          let insertion = base*firstHeat(xOut,xIn+2*y,time)
          let cell = (3*a+b)*3+c
          rows[0] = rows[0]+insertion*pair.insertion.contact[cell]
          rows[1] = rows[1]+insertion*pair.insertion.metric[cell]
{.pop.}

when defined(gfrgHip):
  include loop_ordinary_spectral_pair_gpu

proc pairTerms(grid: SpectralGrid; gauge, flow, energy: float64; clover: bool;
               times: openArray[float64]; output: RealBuffer; gpu: bool) =
  let folded = foldedOrdinaryGrid(grid.shape)
  let stencil = planarStencil(sharedVertexStencils()[])
  var profile = newSeq[float64](4*stencil.profileCount)
  var phases = newSeq[float64](stencil.harmonicCount)
  let volume = float64(grid.modes.len)
  var scale = newSeq[float64](times.len)
  for i,time in times: scale[i] = (time/volume)^2
  var compensation = newSeq[float64](times.len*8)
  template addRows(rows, t, mass: untyped) =
    for i in 0..7:
      let at = 13*t+2+i
      let index = 8*t+i
      let step = mass*scale[t]*rows[i]-compensation[index]
      let updated = output[at]+step
      compensation[index] = (updated-output[at])-step
      output[at] = updated
  when defined(gfrgHip):
    var workspace: SpectralPairGpu
    let offload = gpu and grid.modes.len >= 256
    defer: close(workspace)
    if offload: initialize(workspace)
    var batch = newSeqOfCap[SpectralPair](SpectralPairTile)
    template flushPairs() =
      if batch.len != 0:
        upload(workspace,batch)
        for first in countup(0,times.high,SpectralTimeTile):
          let length = min(SpectralTimeTile,times.len-first)
          project(workspace,batch.len,times.toOpenArray(first,first+length-1))
          for row,pair in batch:
            for node in 0..<length:
              let index = (row*length+node)*8
              let t = first+node
              let rows = cast[ptr UncheckedArray[float64]](addr workspace.output[index])
              addRows(rows,t,pair.multiplicity)
        batch.setLen(0)
  for (ip,weight) in ordinaryModes(folded):
    let p = grid.modes[grid.address(ip)]
    for (iq,count) in stabilizer(grid,ip):
      let q = grid.modes[grid.address(iq)]
      var ir: MomentumIndex
      for a,n in grid.shape: ir[a] = (ip[a]+iq[a]) mod n
      let r = grid.modes[grid.address(ir)]
      let symbols = triangleSymbols(stencil,grid,ip,iq,profile,phases)
      var pair = SpectralPair(p:p,q:q,r:r,mixed:not grid.commuting,
                             multiplicity:float64(weight*count))
      pair.vg = intoFrame(weighted(symbols,gauge,false),p,q,r)
      pair.vf = intoFrame(weighted(symbols,flow,false),p,q,r)
      pair.ve = intoFrame(weighted(symbols,energy,clover),p,q,r)
      if pair.mixed: pair.insertion = insertionMarks(grid,p,q)
      when defined(gfrgHip):
        if offload:
          batch.add pair
          if batch.len == SpectralPairTile: flushPairs()
          continue
      for t,time in times:
        var rows {.noinit.}: array[8,float64]
        pairTime(addr pair,time,ptrData(rows))
        addRows(rows,t,pair.multiplicity)
  when defined(gfrgHip):
    if offload: flushPairs()

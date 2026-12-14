## Request-local finite LW action-square sum. Its folded midpoint line
## transform and signed spatial stencil are shared with action_square.nim.
import action_square, loop_request, loop_ordinary_vertices
when defined(gfrgHip):
  import action_square_gpu

proc dataPtr[T](values: openArray[T]): ptr UncheckedArray[T] =
  if values.len != 0:
    return cast[ptr UncheckedArray[T]](unsafeAddr values[0])

proc actionSquareSpectrum*(request: LoopRequest; stencils: VertexStencils;
                           rates, amplitudes: ptr UncheckedArray[float64]) =
  let nops = request.observables.len
  var shape: array[4, cint]
  var modes = 1
  for axis, extent in request.extents:
    if modes > high(cint).int div (extent div 2 + 1):
      raise newException(LoopNumericalError, "action-square folded grid exceeds native index range")
    shape[axis] = extent.cint
    modes *= extent div 2 + 1

  var kinds = newSeq[cint](nops)
  for i, op in request.observables:
    kinds[i] = (case op
    of energyPlaquette: 1
    of energySymanzik: 0
    of energyClover: 2).cint
  var context: pointer
  defer:
    when defined(gfrgHip):
      if context != nil: fv_gg_device_destroy(context)
  when defined(gfrgHip):
    if request.useGpu and min(request.extents) >= 2:
      let status = fv_gg_device_create(dataPtr(shape), dataPtr(kinds), nops.cint, addr context)
      if status != 0:
        raise newException(LoopNumericalError, "HIP action-square setup failed: " & $fv_gg_device_error(status))

  var packed, scratch, field: seq[float64]
  if context == nil:
    packed = newSeq[float64](10 * modes)
    scratch = newSeq[float64](modes)
    field = newSeq[float64](modes)
    for i in 0..<modes*nops:
      amplitudes[i] = 0
    fv_gg_spectrum_cpu(addr shape, 0, 0, nil, 0, nil, dataPtr(packed), rates)
    var row: int
    for a in 0..3:
      for b in a..3:
        let column = cast[ptr UncheckedArray[float64]](addr packed[row*modes])
        fv_gg_fourier_cpu(addr shape, a.cint, b.cint, 0, column, dataPtr(scratch), column)
        inc row

  let vertices = stencils.ggVertices
  var pairs: array[20, cint]
  var multiplicities: array[10, cint]
  let sectors = fv_gg_sectors(addr shape, dataPtr(pairs), dataPtr(multiplicities))
  for sector in 0 ..< sectors.int:
    let a = pairs[2*sector]
    let b = pairs[2*sector+1]
    let nl = vertices[a.int].len div 11
    let nr = vertices[b.int].len div 11
    let capacity = 2 * nl * nr
    var keys = newSeq[cint](capacity * 9)
    var starts = newSeq[cint](capacity + 1)
    var columns = newSeq[cint](capacity)
    var weights = newSeq[float64](capacity)
    let rows = fv_gg_stencil(addr shape, dataPtr(vertices[a.int]), dataPtr(vertices[b.int]),
                             nl.cint, nr.cint, cubicUnits.cint, dataPtr(keys), dataPtr(starts),
                             dataPtr(columns), dataPtr(weights))
    let nnz = starts[rows.int]
    let count = fv_gg_orbits(addr shape, a, b, nil, nil, nil).int
    if count == 0: continue
    var points = newSeq[array[4,cint]](count)
    var addresses = newSeq[cint](count)
    var masses = newSeq[float64](count)
    if fv_gg_orbits(addr shape, a, b, cast[ptr UncheckedArray[cint]](dataPtr(points)),
                    dataPtr(addresses), dataPtr(masses)) != count.int64:
      raise newException(LoopNumericalError, "action-square orbit count changed during construction")
    let factor = 6.0 * multiplicities[sector].float64

    when defined(gfrgHip):
      if context != nil:
        let status = fv_gg_device_sector(context, a, b, dataPtr(keys),
            cast[ptr UncheckedArray[Point]](dataPtr(points)),
            dataPtr(addresses), dataPtr(masses), factor, count.cint, rows, dataPtr(starts),
            dataPtr(columns), nnz, dataPtr(weights))
        if status != 0:
          raise newException(LoopNumericalError, "HIP action-square contraction failed: " &
                             $fv_gg_device_error(status))
        continue
    var bubbles = newSeq[float64](count)
    fv_gg_contract_cpu(dataPtr(packed), addr shape, dataPtr(keys),
        cast[ptr UncheckedArray[cint]](dataPtr(points)), count.cint, rows, dataPtr(starts),
        dataPtr(columns), dataPtr(weights), dataPtr(bubbles))
    for value in field.mitems: value = 0
    for i, address in addresses:
      field[address.int] = factor * masses[i] * bubbles[i]
    fv_gg_fourier_cpu(addr shape, a, b, 1, dataPtr(field), dataPtr(scratch), dataPtr(field))
    fv_gg_spectrum_cpu(addr shape, a, b, dataPtr(kinds), nops.cint, dataPtr(field),
                       amplitudes, nil)

  when defined(gfrgHip):
    if context != nil:
      let status = fv_gg_device_read(context, rates, amplitudes)
      if status != 0:
        raise newException(LoopNumericalError, "HIP action-square spectrum read failed: " &
                           $fv_gg_device_error(status))

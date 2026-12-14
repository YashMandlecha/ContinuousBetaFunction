## Finite-lattice center terms. See _hisq_center.py and _hisq_flat.py.
import std/[complex, math]
type
  F = ptr UncheckedArray[float64]
  I = ptr UncheckedArray[int64]
  Z = ptr UncheckedArray[Complex64]

proc fv_hisq_tensor_sums*(terms, times, factors: cint; indices: I;
    rule, axes, output: F) =
  ## Integral of each distinct product of one-axis Schwinger sums.
  let nt = int(times)
  for j in 0..<int(terms):
    let power = indices[5*j]-1
    var starts: array[4,int]
    for a in 0..<4:
      starts[a] = (a*int(factors)+int(indices[5*j+a+1]))*nt
    var total = 0.0
    for k in 0..<nt:
      var term = rule[power*nt+k]
      for a in 0..<4:
        term *= axes[starts[a]+k]
      total += term
    output[j] = total

proc fv_hisq_sheet_moments*(nr, nc, nm, residues: cint; paired, repeated: cint;
    phases: F; modes: I; coefficients: Z; labels: I; output: F) =
  for row in 0..<int(nr):
    var weight = 0.0
    for orient in 0..int(paired):
      var grouped: array[81,Complex64]   # characters of (Z3)^4
      for j in 0..<int(nm):
        var amplitude: Complex64
        for color in 0..<int(nc):
          var turn = 0.0
          for a in 0..<4:
            turn += float64(modes[4*j+a])*phases[4*(int(nc)*row+color)+a]
          let angle = float64(1-2*orient)*(2*PI)*turn
          let factor = if repeated != 0 and color == 0: 2.0 else: 1.0
          amplitude += factor*complex(cos(angle),sin(angle))
        let term = coefficients[j]*amplitude
        grouped[labels[2*j]] += term
        grouped[labels[2*j+1]] += conjugate(term)
      var norm = 0.0
      for j in 0..<int(residues):
        norm += abs2(grouped[j])
      weight += 1+grouped[0].re+0.5*norm
    output[row] = weight/float64(1+paired)

type WindRule* {.bycopy.} = object
  nt*, nw*, ns*, low*, degree*: int64
  naik*, atOne*, mass*, start*, refE1*, refDen*, refReg*: float64
  extent*, softCount*, softIndex*, count*: I
  time*, weight*, winding*, refSoft*, hardHeat*, softHeat*, refExp*, series*: F

include fv_hisq_winding_arithmetic

proc fv_hisq_windings*(rule: ptr WindRule; nr, nl, nSheet: cint;
    theta: F; sheets: I; soft, changes, harmonic, pairs, linear, output: F)
 =
  ## Fold the determinant relative to half twists, preserving the extracted
  ## pole and its subnormal limit. CPU rows reuse the same scratch buffers.
  let labels = int(nl)
  let group = nSheet >= 8 and labels <= 3
  for row in 0..<int(nr):
    let point = cast[F](addr theta[row*4*labels])
    for slot in 0..<4*labels:
      windingAxis(rule, labels, slot, point[slot], soft, changes, harmonic)
    if group:
      for pair in 0..<2*labels*labels:
        windingPair(rule, labels, pair, changes, pairs, linear)
    for sheet in 0..<int(nSheet):
      output[row*int(nSheet)+sheet] =
        windingSheet(rule, labels, sheet, group, point, sheets, soft, changes, pairs, linear)

type AxisPointers = ptr UncheckedArray[F]

proc fv_hisq_sparse_logs*(nr, nl, nSheet, nTerms, width: cint; theta: F;
    sheets, modes, maximum: I; coeff, changes, output: F) =
  let labels = int(nl)
  for row in 0..<int(nr):
    for a in 0..<4:
      for j in 0..<labels:
        let base = (a*labels+j)*int(width)
        let x = -2*sin(PI*(theta[(4*row+a)*labels+j]-0.5))^2
        changes[base] = 0.0
        var old = 0.0
        var current = x
        for k in 1..maximum[a]:
          changes[base+k] = current
          let next = (2+2*x)*current-old+2*x
          old = current
          current = next
    for j in 0..<int(nSheet):
      var base: array[4,int64]
      for a in 0..<4:
        base[a] = (a*labels+sheets[4*j+a])*int(width)
      var sum = 0.0
      for t in 0..<int(nTerms):
        let left = pairChange(changes[base[0]+modes[4*t]],changes[base[1]+modes[4*t+1]],1,1)
        let right = pairChange(changes[base[2]+modes[4*t+2]],changes[base[3]+modes[4*t+3]],1,1)
        sum += coeff[t]*pairChange(left,right,1,1)
      output[row*int(nSheet)+j] = sum

proc fv_hisq_direct_tensors*(nterms, nfactors: cint; dims, keys, ranks: I;
    f2, numerators: AxisPointers; mass2: cdouble; scratch, output: F) =
  ## Exact small-grid monomials. Divide each individual Taylor numerator
  ## by Delta before multiplying: a nearly soft mode can have tiny
  ## unnormalized fourth powers even when its normalized term is finite.
  let count = int(nfactors)
  var pos: array[4,int64]
  for i in 0..<dims[0]:
    pos[0] = i
    for j in 0..<dims[1]:
      pos[1] = j
      for k in 0..<dims[2]:
        pos[2] = k
        for l in 0..<dims[3]:
          pos[3] = l
          let gap = mass2+f2[0][i]+f2[1][j]+f2[2][k]+f2[3][l]
          for a in 0..<4:
            for code in 0..<count:
              var product = 1.0
              for mark in 0..<ranks[5*code]:
                let rank = ranks[5*code+1+mark]
                product *= numerators[a][rank*dims[a]+pos[a]]/gap
              scratch[a*count+code] = product
          for term in 0..<int(nterms):
            var product = 1.0
            for a in 0..<4:
              product *= scratch[a*count+keys[5*term+1+a]]
            output[term] += product

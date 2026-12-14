## Sharp shell contraction and smooth-window restoration in the convention
## of A/GENERAL_COMPACT_MATCHING.md and legacy/_holonomy.py.
import std/math

type Doubles = ptr UncheckedArray[float64]

proc fv_compact_shell*(rows, columns: cint; nodes, weights, second, fourth,
    seaSecond, seaFourth, alpha, pairFinite: Doubles;
    seaOrthogonal, fOne, fH2, jOne, c2: float64; p, v: Doubles): cint
 =
  if rows < 1 or columns < 2: return 1
  let width = int(columns)
  let nt = width-1
  var seaStratum, massSecond, massFourth: float64
  var massProject, energyProject = newSeq[array[3, float64]](int(rows))
  for i in 0..<int(rows):
    let g = seaSecond[i]/2
    let b = second[i*width]
    let w = weights[i]
    seaStratum += w*seaFourth[i]
    massSecond += w*(g+b)
    massFourth += w*(fourth[i*width]+g*b)
    let m = w*(b+2*g)
    let h = w*(g+b)
    for j in 0..<int(rows):
      var cosine = 0.0
      for axis in 0..3: cosine += nodes[4*i+axis]*nodes[4*j+axis]
      let z2 = cosine*cosine
      let harmonics = [weights[j], 3*(4*z2-1)*weights[j],
        5*(16*z2*z2-12*z2+1)*weights[j]]
      for k, coefficient in harmonics:
        massProject[j][k] += m*coefficient
        energyProject[j][k] += h*coefficient
  seaStratum *= 9.0/4
  let shapeFinite = seaStratum*fOne+(seaOrthogonal-seaStratum)*fH2
  let singleFinite = (9*fOne-3*fH2)/2
  var massCross: array[3, float64]
  for row, harmonics in massProject:
    for k, h in harmonics: massCross[k] += h*second[row*width]
  let massIntegral = [jOne, jOne*3*massSecond,
    jOne*(seaStratum+(9.0/2)*massFourth+(9.0/4)*(massCross[0]+massCross[1]+massCross[2]))]
  for t in 0..<nt:
    var energySecond, energyFourth: float64
    var cross = massCross
    for i in 0..<int(rows):
      let e = second[i*width+1+t]
      let g = seaSecond[i]/2
      let b = second[i*width]
      energySecond += weights[i]*e
      energyFourth += weights[i]*(fourth[i*width+1+t]+(g+b)*e)
      for k in 0..2: cross[k] += 2*energyProject[i][k]*e
    let projectedSecond = 3*(massSecond+energySecond)
    let projectedFourth = massFourth+energyFourth
    let energyIntegral = [jOne, jOne*projectedSecond,
      jOne*(seaStratum+(9.0/2)*projectedFourth+(9.0/4)*(cross[0]+cross[1]+cross[2]))]
    let finite = [fOne, fOne*projectedSecond, shapeFinite+singleFinite*projectedFourth+
      pairFinite[0]*cross[0]+pairFinite[1]*cross[1]+pairFinite[2]*cross[2]]
    for degree in 0..2:
      p[degree*nt+t] = alpha[t]*energyIntegral[degree]/2
      v[degree*nt+t] = alpha[t]*(finite[degree]+2*c2*energyIntegral[degree]-massIntegral[degree]/4)
  0

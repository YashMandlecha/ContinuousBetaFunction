## Soft root expansion for independent rectangle gauge and flow.
## Write p=v*d and remove v² from the kernel before expanding in v².
import loop_center_flat

type
  Reals = ptr UncheckedArray[float64]

func multiply(a, b: Matrix): Matrix =
  for i in 0..3:
    for j in 0..3:
      for k in 0..3: result[i][j] += a[i][k]*b[k][j]

func trace(a,b: Matrix): float64 =
  for i in 0..3:
    for j in 0..3: result += a[i][j]*b[j][i]

func add(a,b: Matrix): Matrix =
  for i in 0..3:
    for j in 0..3: result[i][j] = a[i][j]+b[i][j]

proc rectangularOrigin*(rows, count: int; gauge, flow, observable: float64;
    clover: bool; directions, times, output: Reals): cint =
  let width = count+1
  for row in 0..<rows:
    var half, square: array[4,Jet]
    var norm: Jet
    for a in 0..3:
      let d = directions[4*row+a]
      let d2 = d*d
      half[a] = [d,-d*d2/24,d*d2*d2/1920,0.0,0.0]
      square[a] = product(half[a],half[a])
      for k in 0..2: norm[k] += square[a][k]
    if norm[0] <= 0: return 1
    var action = symbol(half,gauge,false,square,1)
    var generator = symbol(half,flow,false,square,1)
    let mark = symbol(half,observable,clover,square,1)
    for a in 0..3:
      for b in 0..3:
        let lift = product(half[a],half[b])
        for k in 0..2:
          action[k][a][b] += lift[k]
          generator[k][a][b] += lift[k]
    var inverse: Kernel
    if not inverseJets(action,inverse): return 2
    let base = row*2*width
    let n1 = norm[1]/norm[0]
    output[base] = 2*n1-logGrade(action,inverse,1)
    output[base+width] = 2*norm[2]/norm[0]-n1*n1-logGrade(action,inverse,2)
    let f0 = generator[0]
    let f1 = generator[1]
    let g0 = inverse[0]
    let g1 = inverse[1]
    let f00 = multiply(f0,f0)
    let flow2 = add(multiply(f0,g0),multiply(g0,f0))
    let flow4 = add(add(multiply(f0,g1),multiply(g1,f0)),
                    add(multiply(f1,g0),multiply(g0,f1)))
    let q2 = trace(mark[1],g0)+trace(mark[0],g1)
    let q4 = trace(mark[2],g0)+trace(mark[1],g1)+trace(mark[0],inverse[2])
    let a2 = trace(mark[0],flow2)
    let a4 = trace(mark[1],flow2)+trace(mark[0],flow4)
    let b4 = (trace(mark[0],multiply(f00,g0))+trace(mark[0],multiply(g0,f00)))/2+
      trace(mark[0],multiply(multiply(f0,g0),f0))
    for t in 0..<count:
      let age = times[t]
      output[base+1+t] = q2-age*a2
      output[base+width+1+t] = q4+age*(-a4+age*b4)

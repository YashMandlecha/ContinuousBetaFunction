## First and second link moments of the Fat7 and doubled-Lepage paths.
## The host supplies cos(2p) from its momentum; on device the supplied
## Fourier table gives cos(p) for the algebraic double angle.

template fillSeaPaths*(sine, cosine, doubleCos, epsilon, inner, outer, path: untyped) =
  block:
    for a in 0..<4:
      var product = 1.0
      var doubleSum = 0.0
      let h = 2*sine[a]
      for b in 0..<4:
        if a != b:
          product = product * (1+cosine[b])/2
          doubleSum = doubleSum + doubleCos[b]
      inner[5*a] = product
      outer[5*a] = product+(7+epsilon)/8-doubleSum/4
      path[16*a+5*a] = (9+epsilon)/8
      for b in 0..<4:
        if a == b: continue
        var x = 0.0
        var y = 1.0
        for d in 0..<4:
          if d != a and d != b:
            x = x + cosine[d]
            y = y * cosine[d]
        let prefix = 0.125+(2+x)/16+(2+x+2*y)/48
        let m = 4*a+b
        inner[m] = h*sine[b]*prefix
        outer[m] = inner[m]-h*sine[b]*(1+cosine[b])/2
        path[16*a+4*a+b] = -outer[m]
        path[16*a+4*b+a] = -outer[m]
        path[16*a+5*b] = -h*h*cosine[b]/2
        for d in b+1..<4:
          if d != a:
            let term = -h*h*sine[b]*sine[d]*(5+cosine[6-a-b-d])/24
            path[16*a+4*b+d] = term
            path[16*a+4*d+b] = term

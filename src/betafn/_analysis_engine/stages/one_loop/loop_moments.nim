## Universal, unnormalized SU(3) matrix integrals in the sharp R cap.
## Values and paired truncation variants are from the corresponding
## research_notes/fv-one-loop-2026-11-12/center_constants reports.
type
  Moment* = enum z, r, r2, u, i3, ri3, fs, deltaE
  MomentValues* = array[Moment,float64]
  MomentModel* = object
    name*: string
    values*: MomentValues

const
  sharpMoments* = [z: 0.0019022800, r: 0.03268659, r2: -0.14481663, u: -0.16262833,
                  i3: 0.0048233, ri3: 0.058528, fs: -1.90e-4, deltaE: 1.41e-3]
  momentNames* = ["Z","R","R2","U","I3","RI3","F_S","Delta_E"]

iterator momentModels*(): MomentModel =
  yield MomentModel(values: sharpMoments)
  template variant(first, second: Moment; label: string; a, b: float64) =
    var values = sharpMoments
    values[first] = a
    values[second] = b
    yield MomentModel(name: momentNames[first.ord] & "/" & momentNames[second.ord] & " " & label,
                      values: values)
  variant(z,r,"shape 13, degrees 38/50/66",0.00190228009491789,0.0326865894645854)
  variant(z,r,"shape 13, degrees 38/50/64",0.00190228011505160,0.0326865904231603)
  variant(z,r,"shape 12, degrees 34/44/54/66",0.00190227960913369,0.0326865579336297)
  variant(z,r,"shape 18, degrees 34/44/54/66",0.00190227884762121,0.0326865160371738)
  variant(r2,u,"shape 12, order 5/2",-0.14481664316,-0.16262835635)
  variant(r2,u,"shape 12, order 3",-0.14481662651,-0.16262832433)
  variant(r2,u,"shape 14, order 3",-0.14481663699,-0.16262833366)
  variant(r2,u,"shape 14, order 7/2",-0.14481663283,-0.16262832697)
  variant(i3,ri3,"localized 3/4, 36–48, six terms",0.00482332387,0.05852832487)
  variant(i3,ri3,"localized 1, 36–48, six terms",0.00482332538,0.05852841522)
  variant(i3,ri3,"localized 3/4, 27–36, six terms",0.00482331677,0.05852771467)
  variant(i3,ri3,"gamma 2/5, 64–96, five terms",0.00482298632,0.05850701792)
  variant(i3,ri3,"gamma 2/5, 64–96, four terms",0.00482391455,0.05855954851)
  variant(fs,deltaE,"order 24, half power",-0.00018471,0.00138172)
  variant(fs,deltaE,"order 24, half power and log",-0.00019084,0.00141954)
  variant(fs,deltaE,"order 24, half and integer powers",-0.00018950,0.00141167)
  variant(fs,deltaE,"order 32, half power",-0.00018677,0.00139462)
  variant(fs,deltaE,"order 32, half power and log",-0.00019004,0.00141568)
  variant(fs,deltaE,"order 32, half and integer powers",-0.00018932,0.00141104)
  variant(fs,deltaE,"order 32, shifted binomial",-0.00018990,0.00141900)

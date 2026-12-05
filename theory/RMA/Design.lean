import Std

namespace RMA.Design

/-- A single proposed correction (possibly a pooled neighborhood) has
mismatch budget B, variance V, and frozen residual bounded in magnitude by D. -/
def risk (D B V a : Rat) := ((1-a)*D+a*B)^2 + a^2*V

/-- Exact improvement from using the interior optimal fraction. The normal
equation avoids division and includes zero-curvature cases. -/
theorem shrinkage_gap (D B V best a : Rat)
    (normal : ((D-B)^2+V)*best = D*(D-B)) :
    risk D B V a - risk D B V best = ((D-B)^2+V)*(a-best)^2 := by
  have scaled := congrArg (fun x : Rat => x * (a-best)) normal
  change (((D-B)^2+V)*best)*(a-best) = (D*(D-B))*(a-best) at scaled
  unfold risk
  grind

/-- The frozen prediction minimizes worst-case risk if the neighborhood's
mismatch budget is at least the entire possible base residual. -/
theorem freeze_if_uninformative (D B V a : Rat) (d : 0 ≤ D) (bad : D ≤ B)
    (v : 0 ≤ V) (weight : 0 ≤ a) : risk D B V 0 ≤ risk D B V a := by
  have diff : 0 ≤ B-D := by grind
  have gain := Rat.mul_nonneg weight diff
  have t := Rat.mul_nonneg d gain
  have penalty := Rat.mul_nonneg (Lean.Grind.OrderedRing.sq_nonneg (a := a)) v
  have rem := Lean.Grind.OrderedRing.sq_nonneg (a := a*(B-D))
  unfold risk
  grind

/-- Projection onto [0,1]: if the unconstrained optimum is above one,
the full correction is optimal. -/
theorem full_if_slope (D B V a : Rat) (v : 0 ≤ V) (hi : a ≤ 1)
    (slope : (D-B)^2+V ≤ D*(D-B)) : risk D B V 1 ≤ risk D B V a := by
  let k := (D-B)^2+V
  have hk : 0 ≤ k := by have := Lean.Grind.OrderedRing.sq_nonneg (a := D-B); dsimp [k]; grind
  have quad := Rat.mul_nonneg hk (Lean.Grind.OrderedRing.sq_nonneg (a := 1-a))
  have lin := Rat.mul_nonneg (a := D*(D-B)-k) (b := 1-a) (by dsimp [k]; grind) (by grind)
  dsimp [k] at *
  unfold risk
  grind

end RMA.Design

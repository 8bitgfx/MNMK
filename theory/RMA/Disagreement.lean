import Std

namespace RMA.Disagreement

/-- Mass, signed baseline error (y-f), and proposed forecast change (g-f). -/
structure Atom where
  mass : Rat
  residual : Rat
  change : Rat

def loss (s : List Atom) (a : Rat) :=
  (s.map fun z => z.mass * (z.residual-a*z.change)^2).sum

def edge (s : List Atom) := (s.map fun z => z.mass*z.residual*z.change).sum

def energy (s : List Atom) := (s.map fun z => z.mass*z.change^2).sum

/-- Improvement depends on two directional moments. Shared squared error cancels. -/
theorem gain_identity (s : List Atom) (a : Rat) :
    loss s 0 - loss s a = 2*a*edge s-a^2*energy s := by
  induction s with
  | nil => simp [loss,edge,energy]
  | cons z t ih =>
    simp only [loss,edge,energy,List.map_cons,List.sum_cons] at *
    grind

theorem energy_nonneg (s : List Atom) (pos : ∀ z ∈ s, 0 ≤ z.mass) : 0 ≤ energy s := by
  induction s with
  | nil => change (0 : Rat) ≤ 0; decide
  | cons z t ih =>
    have head := Rat.mul_nonneg (pos z (by simp)) (Lean.Grind.OrderedRing.sq_nonneg (a := z.change))
    have tail := ih (by grind)
    change 0 ≤ z.mass*z.change^2+energy t
    grind

/-- For two endpoints, disagreement must exceed the worse endpoint's excess
MSE before blending can beat the better endpoint. -/
theorem opportunity (s : List Atom) (pos : ∀ z ∈ s, 0 ≤ z.mass)
    (better : loss s 0 ≤ loss s 1) :
    (∃ a : Rat, 0 ≤ a ∧ a ≤ 1 ∧ loss s a < loss s 0) ↔
      loss s 1-loss s 0 < energy s := by
  have endpt := gain_identity s 1
  have q := energy_nonneg s pos
  constructor
  · rintro ⟨a, ha, _, win⟩
    have gain := gain_identity s a
    have cost := Rat.mul_nonneg (Lean.Grind.OrderedRing.sq_nonneg (a := a)) q
    by_cases h : edge s ≤ 0
    · have := Rat.mul_nonneg ha (a := a) (b := -edge s) (by grind)
      grind
    · grind
  · intro h
    have hp : 0 < edge s := by grind
    have hq : 0 < energy s := by grind
    let a := edge s / energy s
    have normal : a*energy s = edge s := Rat.div_mul_cancel (Rat.ne_of_gt hq)
    have ha : 0 < a := by
      exact Rat.lt_of_mul_lt_mul_right (c := energy s) (by grind) q
    have upper : a ≤ 1 := Rat.le_of_mul_le_mul_right (c := energy s) (by grind) hq
    have gain := gain_identity s a
    have prod := Rat.mul_pos ha hp
    have scaled := congrArg (a * ·) normal
    change a*(a*energy s)=a*edge s at scaled
    exact ⟨a, Rat.le_of_lt ha, upper, by grind⟩

/-- A lower bound on alignment and an upper bound on disagreement certify
improvement over leaving the baseline untouched, for a fixed nonnegative step. -/
theorem certified_gain (s : List Atom) (a L U : Rat)
    (ha : 0 ≤ a) (low : L ≤ edge s) (high : energy s ≤ U) :
    2*a*L-a^2*U ≤ loss s 0-loss s a := by
  have := Rat.mul_le_mul_of_nonneg_left low ha
  have := Rat.mul_le_mul_of_nonneg_left high (Lean.Grind.OrderedRing.sq_nonneg (a := a))
  rw [gain_identity]
  grind

/-- Deterministic fast-rate bound for an estimated line search, including
endpoints. tol is the first-order optimality residual in half-loss units. -/
theorem line_search_error (s : List Atom) (a u A Q eps tol : Rat)
    (hq : 0 < energy s)
    (fit : (Q*a-A)*(a-u) ≤ tol)
    (err : -eps ≤ (energy s*a-edge s)-(Q*a-A) ∧
      (energy s*a-edge s)-(Q*a-A) ≤ eps) :
    energy s * (loss s a-loss s u-2*tol) ≤ eps^2 := by
  let delta := a-u
  let noise := (energy s*a-edge s)-(Q*a-A)
  have ga := gain_identity s a
  have gu := gain_identity s u
  have id : loss s a-loss s u =
      2*((Q*a-A)*delta)+2*noise*delta-energy s*delta^2 := by dsimp [noise,delta]; grind
  have upper : loss s a-loss s u-2*tol ≤ 2*noise*delta-energy s*delta^2 := by
    rw [id]; dsimp [delta]; grind
  have scaled := Rat.mul_le_mul_of_nonneg_left upper (Rat.le_of_lt hq)
  have sq := Lean.Grind.OrderedRing.sq_nonneg (a := energy s*delta-noise)
  have rem := Rat.mul_nonneg (a := eps-noise) (b := eps+noise)
    (by dsimp [noise]; grind) (by dsimp [noise]; grind)
  grind

/-- Size of the attainable improvement at an interior optimum. This is
invariant to adding the same irreducible loss to the two forecasts. -/
theorem interior_gain (s : List Atom) (a : Rat) (normal : a*energy s=edge s) :
    4*energy s*(loss s 0-loss s a) =
      (energy s-(loss s 1-loss s 0))^2 := by
  have g := gain_identity s a
  have e := gain_identity s 1
  rw [g]
  have sq := congrArg (fun x : Rat => x^2) normal
  change (a*energy s)^2=(edge s)^2 at sq
  have mult := congrArg (fun x : Rat => x * edge s) normal
  change (a*energy s)*edge s=edge s*edge s at mult
  grind

/-- Unlabeled predictions alone cannot indicate the sign of the edge.
Both worlds have f=0 and g=1 on the identical unit-mass query. -/
theorem same_forecasts_opposite_gain (a : Rat) (lo : 0 < a) (hi : a ≤ 1) :
    loss [⟨1,1,1⟩] a < loss [⟨1,1,1⟩] 0 ∧
    loss [⟨1,-1,1⟩] 0 < loss [⟨1,-1,1⟩] a := by
  have pos := Rat.mul_pos lo (b := 2-a) (by grind)
  have sq := Lean.Grind.OrderedRing.sq_nonneg (a := a)
  simp only [loss,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil]
  grind

end RMA.Disagreement

import Std

namespace RMA.Recency

/-- ageCost bounds drift in the moment being estimated. slack is its
positive-part gap below the cutoff; w is an arbitrary competitor. -/
structure Row where
  ageCost : Rat
  slack : Rat
  w : Rat

private def total (s : List Row) (f : Row → Rat) := (s.map f).sum

private theorem sum_le (s : List Row) (f g : Row → Rat) (h : ∀ r ∈ s, f r ≤ g r) :
    total s f ≤ total s g := by
  induction s with
  | nil => change (0 : Rat) ≤ 0; decide
  | cons r t ih =>
    have head := h r (by simp)
    have tail := ih (by grind)
    change f r+total t f ≤ g r+total t g
    grind

private theorem linear (s : List Row) (f g : Row → Rat) (a b : Rat) :
    total s (fun r => a*f r+b*g r)=a*total s f+b*total s g := by
  induction s with
  | nil => simp [total,Rat.zero_add]
  | cons r t ih =>
    simp only [total,List.map_cons,List.sum_cons] at *
    grind

def bias (s : List Row) := total s fun r => r.ageCost*r.w
def mass (s : List Row) := total s fun r => r.w
def squares (s : List Row) := total s fun r => r.w^2
def slackSquares (s : List Row) := total s fun r => r.slack^2

/-- Squared Cauchy inequality, so irrational square roots need no Lean witnesses. -/
private theorem dot_squared (s : List Row) (hc : 0 < slackSquares s) :
    (total s (fun r => r.slack*r.w))^2 ≤ slackSquares s*squares s := by
  let d := total s (fun r => r.slack*r.w)
  let k := slackSquares s
  have h := sum_le s (fun r => (2*k*d)*(r.slack*r.w))
    (fun r => d^2*r.slack^2+k^2*r.w^2) (by
      intro r _
      have := Lean.Grind.OrderedRing.sq_nonneg (a := d*r.slack-k*r.w)
      grind)
  have scale : (fun (r : Row) => (2*k*d)*(r.slack*r.w)) =
      (fun r => (2*k*d)*(r.slack*r.w)+0*(r.slack*r.w)) := by funext; grind
  rw [scale,linear,linear] at h
  change (2*k*d)*d+0*d ≤ d^2*k+k^2*squares s at h
  change d^2 ≤ k*squares s
  apply Rat.le_of_mul_le_mul_left (c := k) _ hc
  grind

/-- For any normalized competitor below the cutoff in bias alone, its noise
term covers the shortfall. Above-cutoff bias already gives the lower bound. -/
theorem cutoff_lower_bound (s : List Row) (cutoff : Rat) (hc : 0 < slackSquares s)
    (normalized : mass s=1) (below : bias s ≤ cutoff)
    (conditions : ∀ r ∈ s, 0 ≤ r.w ∧ cutoff-r.ageCost ≤ r.slack) :
    (cutoff-bias s)^2 ≤ slackSquares s*squares s := by
  have sum := sum_le s (fun r => cutoff*r.w+(-1)*(r.ageCost*r.w)) (fun r => r.slack*r.w) (by
    intro r hr
    have h := conditions r hr
    have := Rat.mul_le_mul_of_nonneg_right h.2 h.1
    grind)
  rw [linear] at sum
  change cutoff*mass s+(-1)*bias s ≤ _ at sum
  rw [normalized] at sum
  let d := total s (fun r => r.slack*r.w)
  have cmp : cutoff-bias s ≤ d := by dsimp [d]; grind
  have diff := Rat.mul_nonneg (a := d-(cutoff-bias s)) (b := d+(cutoff-bias s))
    (by grind) (by grind)
  have upper := dot_squared s hc
  change d^2 ≤ _ at upper
  grind

/-- Attainment with w proportional to the positive-part deficits. For
scale = 1 / sum(slack), the noise term exactly covers the shortfall. -/
theorem cutoff_attained (s : List Row) (cutoff scale : Rat)
    (normalized : mass s=1)
    (shape : ∀ r ∈ s, r.w=scale*r.slack ∧
      (r.slack=0 ∨ r.slack=cutoff-r.ageCost)) :
    cutoff-bias s=scale*slackSquares s ∧ squares s=scale^2*slackSquares s := by
  have diff : total s (fun r => cutoff*r.w+(-1)*(r.ageCost*r.w)) =
      total s (fun r => scale*r.slack^2+0*r.slack^2) := by
    apply Rat.le_antisymm <;> apply sum_le <;> intro r hr <;>
      obtain ⟨hw, hs⟩ := shape r hr <;> rcases hs with h | h <;> rw [hw,h] <;> grind
  have energy : total s (fun r => r.w^2) =
      total s (fun r => scale^2*r.slack^2+0*r.slack^2) := by
    apply Rat.le_antisymm <;> apply sum_le <;> intro r hr <;> rw [(shape r hr).1] <;> grind
  rw [linear,linear] at diff
  rw [linear] at energy
  change cutoff*mass s+(-1)*bias s=scale*slackSquares s+0*slackSquares s at diff
  change squares s=scale^2*slackSquares s+0*slackSquares s at energy
  rw [normalized] at diff
  grind

end RMA.Recency

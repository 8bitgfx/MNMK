import Std
import RMA.Acquisition
import RMA.DelayedBudget
import RMA.Design
import RMA.Weights
import RMA.Trend
import RMA.Disagreement
import RMA.Recency

/-! Exact finite-distribution calculations for a fixed local residual expert. -/
namespace RMA

variable {Ω : Type}

/-- Each atom stores its probability mass and outcome. -/
def mean (atoms : List (Rat × Ω)) (f : Ω → Rat) : Rat :=
  (atoms.map fun (p, x) => p * f x).sum

private theorem mean_zero (s : List (Rat × Ω)) : mean s (fun _ => 0) = 0 := by
  induction s with
  | nil => rfl
  | cons e t ih =>
    change e.1 * 0 + mean t (fun _ => 0) = 0
    grind

private theorem mean_affine (s : List (Rat × Ω)) (f g : Ω → Rat) (a b : Rat) :
    mean s (fun x => a * f x + b * g x) = a * mean s f + b * mean s g := by
  induction s with
  | nil => simp [mean, Rat.zero_add]
  | cons h t ih =>
    simp only [mean, List.map_cons, List.sum_cons] at *
    grind

/-- Weighted sum of single-neighbor predictions or label noises. -/
def mix (ws : List (Rat × (Ω → Rat))) (x : Ω) : Rat :=
  (ws.map fun (w, f) => w * f x).sum

def concentration (ws : List (Rat × (Ω → Rat))) : Rat :=
  (ws.map fun e => e.1 ^ 2).sum

private theorem mix_mean_zero (s : List (Rat × Ω)) (ws : List (Rat × (Ω → Rat)))
    (h : ∀ e ∈ ws, mean s e.2 = 0) : mean s (mix ws) = 0 := by
  induction ws with
  | nil => exact mean_zero s
  | cons e t ih =>
    change mean s (fun x => e.1 * e.2 x + mix t x) = 0
    simpa [h e (by simp), ih (by grind), Rat.zero_add] using mean_affine s e.2 (mix t) e.1 1

private theorem cross_zero (s : List (Rat × Ω)) (f : Ω → Rat)
    (ws : List (Rat × (Ω → Rat))) (h : ∀ e ∈ ws, mean s (fun x => f x * e.2 x) = 0) :
    mean s (fun x => f x * mix ws x) = 0 := by
  induction ws with
  | nil => simpa [mix, Rat.mul_zero] using mean_zero (Ω := Ω) s
  | cons e t ih =>
    have eqn : (fun x => f x * mix (e :: t) x) =
        (fun x => e.1 * (f x * e.2 x) + 1 * (f x * mix t x)) := by
      funext x
      simp [mix]
      grind
    rw [eqn, mean_affine, h e (by simp), ih (by grind)]
    simp [Rat.zero_add]

/-- Pairwise uncorrelated centered noises with common variance. -/
theorem mix_second_moment (s : List (Rat × Ω)) (ws : List (Rat × (Ω → Rat))) (v : Rat)
    (diag : ∀ e ∈ ws, mean s (fun x => e.2 x ^ 2) = v)
    (orth : ws.Pairwise fun e d => mean s (fun x => e.2 x * d.2 x) = 0) :
    mean s (fun x => mix ws x ^ 2) = v * concentration ws := by
  induction ws with
  | nil => simpa [mix, concentration, show (0 : Rat)^2 = 0 by decide] using mean_zero (Ω := Ω) s
  | cons e t ih =>
    obtain ⟨hc, ht⟩ := List.pairwise_cons.mp orth
    have expand : (fun x => mix (e :: t) x ^ 2) = (fun x =>
        e.1 ^ 2 * (e.2 x ^ 2) + 1 * ((2 * e.1) * (e.2 x * mix t x) + 1 * (mix t x ^ 2))) := by
      funext x
      change (e.1 * e.2 x + mix t x)^2 = _
      grind
    rw [expand, mean_affine, mean_affine, diag e (by simp), cross_zero s e.2 t hc,
      ih (by grind) ht]
    simp [concentration]
    grind

/-- Expected squared error of the shrunken correction. The signed bias before
shrinkage is determined by the current residual and weighted neighbor residual. -/
theorem correction_risk (s : List (Rat × Ω)) (ws : List (Rat × (Ω → Rat)))
    (delta drift a v : Rat) (mass : mean s (fun _ => 1) = 1)
    (center : ∀ e ∈ ws, mean s e.2 = 0)
    (diag : ∀ e ∈ ws, mean s (fun x => e.2 x ^ 2) = v)
    (orth : ws.Pairwise fun e d => mean s (fun x => e.2 x * d.2 x) = 0) :
    mean s (fun x => (delta - a * (drift + mix ws x))^2) =
      (delta - a * drift)^2 + a^2 * v * concentration ws := by
  have expand : (fun x => (delta - a * (drift + mix ws x))^2) =
      (fun x => (delta - a * drift)^2 * (1 : Rat) + 1 *
        ((-2 * a * (delta - a * drift)) * mix ws x + a^2 * (mix ws x ^ 2))) := by
    funext x
    grind
  rw [expand, mean_affine, mean_affine, mass, mix_mean_zero s ws center,
    mix_second_moment s ws v diag orth]
  grind

/-- A full correction matching the current drift beats the frozen prediction
exactly when the signal exceeds the weighted noise variance. -/
theorem matched_improves_iff (delta v q : Rat) :
    (delta - 1 * delta)^2 + 1^2 * v * q < delta^2 ↔ v * q < delta^2 := by grind

/-- Two streams agree through the latest label, then move at opposite speeds.
The forecast is shared because their observed histories coincide. -/
theorem delay_floor (c speed : Rat) (delay : Nat) :
    (speed * delay)^2 ≤ max ((c - speed * delay)^2) ((c + speed * delay)^2) := by
  have h : 0 ≤ c^2 := Lean.Grind.OrderedRing.sq_nonneg
  have h₁ := Std.left_le_max (a := (c - speed * delay)^2) (b := (c + speed * delay)^2)
  have h₂ := Std.right_le_max (a := (c - speed * delay)^2) (b := (c + speed * delay)^2)
  grind

theorem delay_floor_attained (speed : Rat) (delay : Nat) :
    max ((0 - speed * delay)^2) ((0 + speed * delay)^2) = (speed * delay)^2 := by
  grind

private theorem mean_mono (s : List (Rat × Ω)) (f g : Ω → Rat)
    (mass : ∀ e ∈ s, 0 ≤ e.1) (le : ∀ e ∈ s, f e.2 ≤ g e.2) :
    mean s f ≤ mean s g := by
  induction s with
  | nil => change (0 : Rat) ≤ 0; decide
  | cons e t ih =>
    have head := Lean.Grind.OrderedRing.mul_le_mul_of_nonneg_left (le e (by simp)) (mass e (by simp))
    have tail := ih (by grind) (by grind)
    change e.1 * f e.2 + mean t f ≤ e.1 * g e.2 + mean t g
    grind

/-- A two-sided local regularity assumption at each retrieved neighbor bounds
the squared bias by the squared weighted radius (in space and in time). -/
theorem geometry_bias (s : List (Rat × Ω)) (residual dist age : Ω → Rat)
    (delta L v : Rat) (norm : mean s (fun _ => 1) = 1)
    (pos : ∀ e ∈ s, 0 ≤ e.1)
    (locality : ∀ e ∈ s,
      -(L * dist e.2 + v * age e.2) ≤ delta - residual e.2 ∧
      delta - residual e.2 ≤ L * dist e.2 + v * age e.2) :
    (delta - mean s residual)^2 ≤ (L * mean s dist + v * mean s age)^2 := by
  let gap := fun x => delta * (1 : Rat) + (-1) * residual x
  let radius := fun x => L * dist x + v * age x
  have hi := mean_mono s gap radius pos (by intro e he; have := (locality e he).2; dsimp [gap, radius]; grind)
  have lo := mean_mono s (fun x => (-L) * dist x + (-v) * age x) gap pos
    (by intro e he; have := (locality e he).1; dsimp [gap]; grind)
  dsimp [gap, radius] at hi lo
  rw [mean_affine, mean_affine, norm] at hi lo
  let b := delta - mean s residual
  let r := L * mean s dist + v * mean s age
  have h₁ : 0 ≤ r - b := by dsimp [r, b]; grind
  have h₂ : 0 ≤ r + b := by dsimp [r, b]; grind
  have product := Lean.Grind.OrderedRing.mul_nonneg h₁ h₂
  change b^2 ≤ r^2
  grind

/-- Compare two full corrections under the same marginal label noise variance.
A reduction in squared bias must pay for any increase in weight concentration. -/
theorem geometry_improves_iff (treeBias rawBias treeQ rawQ variance : Rat) :
    treeBias^2 + variance * treeQ < rawBias^2 + variance * rawQ ↔
      variance * (treeQ - rawQ) < rawBias^2 - treeBias^2 := by grind

/-- Joint likelihoods can vary each round (the experts may learn from history).
The ratio is the posterior-weighted probability of this round's revealed label. -/
def sequentialLikelihood (f a : Rat) : List (Rat × Rat) → Rat
  | [] => 1
  | (p, q) :: tail =>
    ((f*p + a*q) / (f+a)) * sequentialLikelihood (f*p) (a*q) tail

theorem likelihood_identity (xs : List (Rat × Rat)) (f a : Rat)
    (hf : 0 < f) (ha : 0 < a) (hp : ∀ x ∈ xs, 0 < x.1 ∧ 0 < x.2) :
    (f+a) * sequentialLikelihood f a xs =
      f * (xs.map Prod.fst).prod + a * (xs.map Prod.snd).prod := by
  induction xs generalizing f a with
  | nil => simp [sequentialLikelihood]
  | cons x tail ih =>
    obtain ⟨p,q⟩ := x
    obtain ⟨h₁,h₂⟩ := hp (p,q) (by simp)
    have next := ih (f*p) (a*q) (Rat.mul_pos hf h₁) (Rat.mul_pos ha h₂) (by grind)
    have cancel := Rat.div_mul_cancel (a := f*p+a*q) (b := f+a) (by grind)
    simp only [sequentialLikelihood, List.map_cons, List.prod_cons]
    calc
      _ = (((f*p+a*q)/(f+a)) * (f+a)) * sequentialLikelihood (f*p) (a*q) tail := by grind
      _ = _ := by rw [cancel, next]; grind

private theorem positive_product (xs : List (Rat × Rat)) (g : Rat × Rat → Rat)
    (h : ∀ x ∈ xs, 0 < g x) : 0 < (xs.map g).prod := by
  induction xs with
  | nil => change (0 : Rat) < 1; decide
  | cons x tail ih => exact Rat.mul_pos (h x (by simp)) (ih (by grind))

/-- Taking negative logs yields at most log 2 excess cumulative loss against either expert. -/
theorem equal_prior_budget (xs : List (Rat × Rat))
    (hp : ∀ x ∈ xs, 0 < x.1 ∧ 0 < x.2) :
    max (xs.map Prod.fst).prod (xs.map Prod.snd).prod ≤ 2 * sequentialLikelihood 1 1 xs := by
  have h := likelihood_identity xs 1 1 (by decide) (by decide) hp
  have h₁ := positive_product xs Prod.fst (by intro x hx; exact (hp x hx).1)
  have h₂ := positive_product xs Prod.snd (by intro x hx; exact (hp x hx).2)
  grind

/-- Expand an inner product with a neighbor mixture into individual cross moments. -/
def crossRow (s : List (Rat × Ω)) (f : Ω → Rat) (ws : List (Rat × (Ω → Rat))) : Rat :=
  (ws.map fun e => e.1 * mean s (fun x => f x * e.2 x)).sum

private theorem cross_expand (s : List (Rat × Ω)) (f : Ω → Rat)
    (ws : List (Rat × (Ω → Rat))) :
    mean s (fun x => f x * mix ws x) = crossRow s f ws := by
  induction ws with
  | nil => simpa [mix, crossRow, Rat.mul_zero] using mean_zero s
  | cons e t ih =>
    have eqn : (fun x => f x * mix (e :: t) x) =
        (fun x => e.1 * (f x * e.2 x) + 1 * (f x * mix t x)) := by
      funext x
      change f x * (e.1 * e.2 x + mix t x) = _
      grind
    rw [eqn, mean_affine, ih]
    simp [crossRow]

/-- With centered noises, the double sum is the covariance quadratic form. -/
theorem correlated_risk (s : List (Rat × Ω)) (ws : List (Rat × (Ω → Rat)))
    (delta drift a : Rat) (mass : mean s (fun _ => 1) = 1)
    (center : ∀ e ∈ ws, mean s e.2 = 0) :
    mean s (fun x => (delta - a * (drift + mix ws x))^2) =
      (delta - a * drift)^2 + a^2 * (ws.map fun e => e.1 * crossRow s e.2 ws).sum := by
  have square : (fun x => mix ws x ^ 2) = (fun x => mix ws x * mix ws x) := by funext; grind
  have swap (e : Rat × (Ω → Rat)) :
      mean s (fun x => mix ws x * e.2 x) = crossRow s e.2 ws := by
    rw [← cross_expand]
    congr 1
    funext
    grind
  have expand : (fun x => (delta - a * (drift + mix ws x))^2) =
      (fun x => (delta - a * drift)^2 * (1 : Rat) + 1 *
        ((-2 * a * (delta - a * drift)) * mix ws x + a^2 * (mix ws x ^ 2))) := by
    funext x
    grind
  rw [expand, mean_affine, mean_affine, mass, mix_mean_zero s ws center,
    square, cross_expand]
  simp [crossRow, swap, Rat.zero_add]

/-- For two opposite residual regimes, q is the normalized kernel mass
assigned to the wrong regime. The variance terms allow unequal neighbor counts. -/
theorem contamination_crossover (delta q treeVar rawVar : Rat) :
    treeVar < (delta - ((1-q)*delta + q*(-delta)))^2 + rawVar ↔
    treeVar - rawVar < 4*q^2*delta^2 := by grind

end RMA

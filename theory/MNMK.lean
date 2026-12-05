import Std

/-! Exact finite-distribution calculations for a fixed local residual expert. -/
namespace MNMK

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

end MNMK

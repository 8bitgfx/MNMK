import Std

namespace RMA.Acquisition

/-- Each input is an action cost already weighted by the probability of the
verification outcome. The two actions have costs (a,b) or (c,d) in the two branches. -/
def gain (a b c d : Rat) : Rat :=
  min (a + b) (c + d) - (min a c + min b d)

theorem gain_nonnegative (a b c d : Rat) : 0 ≤ gain a b c d := by
  unfold gain
  simp only [Rat.min_def]
  split <;> split <;> split <;> grind

theorem gain_positive_iff (a b c d : Rat) :
    0 < gain a b c d ↔ (a < c ∧ d < b) ∨ (c < a ∧ b < d) := by
  unfold gain
  simp only [Rat.min_def]
  split <;> split <;> split <;> grind

/-- Under a uniform error bound e on total candidate values, selecting by
estimated value gives at most 2e regret against every other candidate. -/
theorem selection_regret (chosen other estChosen estOther e : Rat)
    (hc : estChosen - chosen ≤ e) (ho : other - estOther ≤ e)
    (hs : estOther ≤ estChosen) : other - chosen ≤ 2 * e := by grind

/-- x and y are the two probability-weighted shares of the original action
cost difference, hence have the same sign. Learning shifts that difference
by -h or +h in the two branches. For positive dependence h is the covariance
of the two labels times the sum of the error costs. -/
theorem covariance_ceiling (x y h : Rat) (hh : 0 ≤ h)
    (same : (0 ≤ x ∧ 0 ≤ y) ∨ (x ≤ 0 ∧ y ≤ 0)) :
    gain (x - h) (y + h) 0 0 ≤ h := by
  unfold gain
  simp only [Rat.min_def]
  split <;> split <;> split <;> grind

theorem ceiling_at_threshold (h : Rat) (hh : 0 ≤ h) :
    gain (0 - h) (0 + h) 0 0 = h := by
  unfold gain
  simp only [Rat.min_def]
  split <;> split <;> split <;> grind

end RMA.Acquisition

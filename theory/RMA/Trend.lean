import Std
namespace RMA.Trend

/-- A uniform one-step increment bound telescopes across any integer lag. -/
private theorem drift (r : Nat → Rat) (v : Rat)
    (step : ∀ n, r (n+1)-r n ≤ v) (t h : Nat) :
    r (t+h)-r t ≤ (h : Rat)*v := by
  induction h with
  | zero => simp; grind
  | succ h ih =>
    have last := step (t+h)
    change r (t+h+1)-r t ≤ ((h+1 : Nat) : Rat)*v
    grind

/-- A one-step second-difference bound yields a lag-h curvature budget A*h². -/
theorem curvature (r : Nat → Rat) (A : Rat)
    (step : ∀ n, r (n+2)-2*r (n+1)+r n ≤ A) (t h : Nat) :
    r ((t+h)+h)-2*r (t+h)+r t ≤ A*(h : Rat)^2 := by
  let slope := fun n => r (n+1)-r n
  have bound : ∀ n, slope (n+1)-slope n ≤ A := by
    intro n
    have := step n
    dsimp [slope]; grind
  let span := fun n => r (n+h)-r n
  have spanStep : ∀ n, span (n+1)-span n ≤ (h : Rat)*A := by
    intro n
    have := drift slope A bound n h
    dsimp [span,slope] at *
    rw [show n+1+h = n+h+1 by omega]
    grind
  have := drift span ((h : Rat)*A) spanStep t h
  dsimp [span] at *
  grind

/-- Exact error decomposition for a trend estimate from two noisy labels.
cov is the covariance of centered errors and vOld/vNew their variances. -/
theorem trend_risk (Ω : Type) (E : (Ω → Rat) → Rat)
    (linear : ∀ (f g : Ω → Rat) (a b : Rat),
      E (fun x => a*f x+b*g x) = a*E f+b*E g)
    (mass : E (fun _ => 1) = 1)
    (old recent : Ω → Rat) (ho : E old = 0) (hr : E recent = 0) (bias : Rat) :
    E (fun x => (bias+2*recent x-old x)^2) =
    bias^2+4*E (fun x => recent x^2)+E (fun x => old x^2)-4*E (fun x => recent x*old x) := by
  have eqn : (fun x => (bias+2*recent x-old x)^2) = (fun x =>
    bias^2*(1 : Rat)+1*((4*bias)*recent x+1*((-2*bias)*old x+1*(
      4*(recent x^2)+1*(1*(old x^2)+(-4)*(recent x*old x)))))) := by
    funext x
    grind
  rw [eqn, linear, linear, linear, linear, linear, mass, ho, hr]
  grind

/-- Compare the two worst-case upper bounds under equal variances. -/
theorem prefer_trend_bound (A v V cov : Rat) (h : Nat) :
    (A*(h : Rat)^2)^2+5*V-4*cov < (v*(h : Rat))^2+V ↔
    (A*(h : Rat)^2)^2+4*(V-cov) < (v*(h : Rat))^2 := by grind

/-- Two-sided curvature gives a two-sided forecast-bias interval. -/
theorem trend_bias (r : Nat → Rat) (A : Rat) (t h : Nat)
    (smooth : ∀ n, -A ≤ r (n+2)-2*r (n+1)+r n ∧ r (n+2)-2*r (n+1)+r n ≤ A) :
    -(A*(h : Rat)^2) ≤ r ((t+h)+h)-2*r (t+h)+r t ∧
      r ((t+h)+h)-2*r (t+h)+r t ≤ A*(h : Rat)^2 := by
  have lo := curvature (fun n => -r n) A (by intro n; have := (smooth n).1; grind) t h
  exact ⟨by grind, curvature r A (fun n => (smooth n).2) t h⟩

end RMA.Trend

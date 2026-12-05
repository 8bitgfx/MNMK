import Std

/-! Finite sums over a fixed list of coordinates. Coordinate 0 can represent the
frozen prediction, with zero label noise. All arithmetic is exact. -/
namespace RMA.Weights

variable {ι : Type}

def total (I : List ι) (f : ι → Rat) : Rat := (I.map f).sum

private theorem linear (I : List ι) (f g : ι → Rat) (a b : Rat) :
    total I (fun i => a*f i + b*g i) = a*total I f + b*total I g := by
  induction I with
  | nil => simp [total, Rat.zero_add]
  | cons i t ih =>
    simp only [total, List.map_cons, List.sum_cons] at *
    grind

private theorem mono (I : List ι) (f g : ι → Rat) (h : ∀ i ∈ I, f i ≤ g i) :
    total I f ≤ total I g := by
  induction I with
  | nil => change (0 : Rat) ≤ 0; decide
  | cons i t ih =>
    have head := h i (by simp)
    have tail := ih (by grind)
    change f i + total t f ≤ g i + total t g
    grind

def avg (I : List ι) (w f : ι → Rat) := total I fun i => w i * f i

structure Simplex (I : List ι) (w : ι → Rat) : Prop where
  pos : ∀ i ∈ I, 0 ≤ w i
  mass : total I w = 1

private theorem shift (I : List ι) (w f : ι → Rat) (c : Rat) (hw : Simplex I w) :
    avg I w (fun i => f i+c) = avg I w f+c := by
  have eqn : (fun i => w i*(f i+c)) = (fun i => 1*(w i*f i)+c*w i) := by funext; grind
  unfold avg
  rw [eqn, linear, hw.mass]
  grind

private theorem avg_le (I : List ι) (w f g : ι → Rat) (hw : Simplex I w) (e : Rat)
    (h : ∀ i ∈ I, f i ≤ g i+e) : avg I w f ≤ avg I w g+e := by
  rw [← shift I w g e hw]
  exact mono I _ _ fun i hi => Rat.mul_le_mul_of_nonneg_left (h i hi) (hw.pos i hi)

def objective (I : List ι) (b : ι → Rat) (C : ι → ι → Rat) (w : ι → Rat) :=
  (avg I w b)^2 + avg I w (fun i => avg I w (C i))

private theorem sq_diff_le (x y M e : Rat) (hx : 0 ≤ x) (hy : 0 ≤ y)
    (mx : x ≤ M) (my : y ≤ M) (d : x ≤ y+e) (he : 0 ≤ e) :
    x^2 ≤ y^2 + 2*M*e := by
  have p := Rat.mul_nonneg (a := e-(x-y)) (b := x+y) (by grind) (by grind)
  have q := Rat.mul_nonneg (a := 2*M-(x+y)) (b := e) (by grind) he
  grind

private theorem avg_range (I : List ι) (w b : ι → Rat) (M : Rat) (hw : Simplex I w)
    (bounds : ∀ i ∈ I, 0 ≤ b i ∧ b i ≤ M) : 0 ≤ avg I w b ∧ avg I w b ≤ M := by
  have zero : avg I w (fun _ => 0) = 0 := by
    clear hw bounds
    induction I with
    | nil => rfl
    | cons i t ih =>
      change w i*0 + avg t w (fun _ => 0) = 0
      rw [ih]; grind
  have lo := avg_le I w (fun _ => 0) b hw 0 (by intro i hi; have := (bounds i hi).1; grind)
  have hi := avg_le I w b (fun _ => 0) hw M (by intro i hi; have := (bounds i hi).2; grind)
  grind

/-- One-sided entry errors become a uniform one-sided objective error.
Use in both directions for two-sided input estimates. -/
theorem objective_error (I : List ι) (w b bh : ι → Rat) (C Ch : ι → ι → Rat)
    (M e k : Rat) (hw : Simplex I w) (he : 0 ≤ e)
    (hb : ∀ i ∈ I, 0 ≤ b i ∧ b i ≤ M)
    (hh : ∀ i ∈ I, 0 ≤ bh i ∧ bh i ≤ M)
    (errors : ∀ i ∈ I, b i ≤ bh i+e)
    (cov : ∀ i ∈ I, ∀ j ∈ I, C i j ≤ Ch i j+k) :
    objective I b C w ≤ objective I bh Ch w + (2*M*e+k) := by
  have h₁ := avg_range I w b M hw hb
  have h₂ := avg_range I w bh M hw hh
  have bias := sq_diff_le _ _ M e h₁.1 h₂.1 h₁.2 h₂.2 (avg_le I w b bh hw e errors) he
  have noise := avg_le I w (fun i => avg I w (C i)) (fun i => avg I w (Ch i)) hw k
    fun i hi => avg_le I w (C i) (Ch i) hw k (cov i hi)
  unfold objective
  grind

/-- Allows a numerically approximate minimizer and asymmetric error budgets. -/
theorem oracle_transfer {α : Type} (F G : α → Rat) (ok : α → Prop) (chosen oracle : α)
    (up down tol : Rat) (hc : ok chosen) (ho : ok oracle)
    (upper : ∀ w, ok w → F w ≤ G w+up) (lower : ∀ w, ok w → G w ≤ F w+down)
    (fit : G chosen ≤ G oracle+tol) : F chosen ≤ F oracle+up+down+tol := by
  have := upper chosen hc
  have := lower oracle ho
  grind

def diagonalRisk (I : List ι) (b v w : ι → Rat) :=
  (avg I w b)^2 + total I (fun i => v i * (w i)^2)

/-- The tangent inequality is sufficient globally because the remaining
quadratic terms are nonnegative. The variance of the frozen coordinate is zero. -/
theorem diagonal_optimal (I : List ι) (b v w u : ι → Rat) (level : Rat)
    (hw : Simplex I w) (hu : Simplex I u) (hv : ∀ i ∈ I, 0 ≤ v i)
    (above : ∀ i ∈ I, level ≤ avg I w b * b i + v i*w i)
    (support : ∀ i ∈ I, w i = 0 ∨ avg I w b * b i + v i*w i = level) :
    diagonalRisk I b v w ≤ diagonalRisk I b v u := by
  let B := avg I w b
  let gradient := fun i => B*b i+v i*w i
  have station : avg I w gradient = level := by
    have eqn := linear I w w level 0
    have same : total I (fun i => w i * gradient i) = total I (fun i => level*w i+0*w i) := by
      apply Rat.le_antisymm <;> apply mono <;> intro i hi <;>
        dsimp [gradient,B] <;> rcases support i hi with hz | he <;> first | rw [hz]; grind | rw [he]; grind
    unfold avg
    rw [same, eqn, hw.mass]; grind
  have direction : level ≤ avg I u gradient := by
    have h := mono I (fun i => level*u i+0*u i) (fun i => u i*gradient i) (by
      intro i hi
      have hh := Rat.mul_le_mul_of_nonneg_left (above i hi) (hu.pos i hi)
      dsimp [gradient,B]; grind)
    rw [linear, hu.mass] at h
    unfold avg; grind
  have lin (x : ι → Rat) : avg I x gradient =
      B*avg I x b + total I (fun i => v i*w i*x i) := by
    have eqn : (fun i => x i * gradient i) =
        (fun i => B*(x i*b i)+1*(v i*w i*x i)) := by funext; dsimp [gradient]; grind
    unfold avg; rw [eqn, linear]; grind
  have curvature := mono I (fun i => 2*(v i*w i*u i) + (-1)*(v i*(w i)^2))
    (fun i => v i*(u i)^2) (by
      intro i hi
      have := Rat.mul_nonneg (hv i hi) (Lean.Grind.OrderedRing.sq_nonneg (a := u i-w i))
      grind)
  rw [linear] at curvature
  have self : (fun i => v i*w i*w i) = (fun i => v i*(w i)^2) := by funext; grind
  rw [lin, self] at station
  rw [lin] at direction
  have sq := Lean.Grind.OrderedRing.sq_nonneg (a := avg I u b-B)
  change B^2 + _ ≤ _
  unfold diagonalRisk
  dsimp [B] at *
  grind

/-- Positive-part threshold supplies the two optimality conditions for each
positive-variance neighbor, including ties and zero bias. -/
theorem threshold_coordinate (B b v w tau : Rat) (hb : 0 ≤ B) (hv : 0 < v)
    (rule : v*w = B*max 0 (tau-b)) :
    B*tau ≤ B*b+v*w ∧ (w = 0 ∨ B*b+v*w = B*tau) := by
  by_cases h : tau ≤ b
  · have z : max 0 (tau-b) = 0 := by grind
    rw [z] at rule
    have order := Rat.mul_le_mul_of_nonneg_left h hb
    have hz : w = 0 := by
      exact (Rat.mul_eq_zero.mp (by simpa using rule)).resolve_left (Rat.ne_of_gt hv)
    grind
  · have z : max 0 (tau-b) = tau-b := by grind
    rw [z] at rule
    grind

/-- Normalization of residual bias with leftover weight on the frozen model,
when w_i is proportional to positive bias reduction divided by variance. -/
theorem anchored_normalizer (I : List ι) (D B : Rat) (b w strength : ι → Rat)
    (normal : B*(1+total I strength)=D)
    (rule : ∀ i ∈ I, w i*(D-b i)=B*strength i) :
    (1-total I w)*D+avg I w b=B := by
  have eqn : total I (fun i => D*w i+(-1)*(w i*b i)) =
      total I (fun i => B*strength i+0*strength i) := by
    apply Rat.le_antisymm <;> apply mono <;> intro i hi <;> have := rule i hi <;> grind
  rw [linear,linear] at eqn
  unfold avg; grind

/-- End-to-end plug-in bound. Inputs have two-sided elementwise errors;
the estimate may be minimized inexactly. The comparator is arbitrary. -/
theorem estimated_design (I : List ι) (b bh : ι → Rat) (C Ch : ι → ι → Rat)
    (w u : ι → Rat) (M e k tol : Rat) (hw : Simplex I w) (hu : Simplex I u)
    (he : 0 ≤ e) (hb : ∀ i ∈ I, 0 ≤ b i ∧ b i ≤ M)
    (hh : ∀ i ∈ I, 0 ≤ bh i ∧ bh i ≤ M)
    (err : ∀ i ∈ I, b i ≤ bh i+e ∧ bh i ≤ b i+e)
    (cov : ∀ i ∈ I, ∀ j ∈ I, C i j ≤ Ch i j+k ∧ Ch i j ≤ C i j+k)
    (fit : objective I bh Ch w ≤ objective I bh Ch u+tol) :
    objective I b C w ≤ objective I b C u + 4*M*e + 2*k + tol := by
  have upper := objective_error I w b bh C Ch M e k hw he hb hh
    (fun i hi => (err i hi).1) (fun i hi j hj => (cov i hi j hj).1)
  have lower := objective_error I u bh b Ch C M e k hu he hh hb
    (fun i hi => (err i hi).2) (fun i hi j hj => (cov i hi j hj).2)
  grind

/-- Optimality of the constructed kernel, including the zero-variance frozen
coordinate. tau may fall below D only when all mass goes to neighbors. -/
theorem joint_threshold_optimal (I : List ι) (D tau B : Rat) (b v w : ι → Rat)
    (mass : total I w ≤ 1) (nw : ∀ i ∈ I, 0 ≤ w i) (hv : ∀ i ∈ I, 0 < v i)
    (hB : 0 ≤ B) (ht : tau ≤ D) (boundary : tau = D ∨ total I w = 1)
    (bias : (1-total I w)*D+avg I w b = B)
    (kernel : ∀ i ∈ I, v i*w i = B*max 0 (tau-b i))
    (u : Option ι → Rat) (feasible : Simplex (none :: I.map some) u) :
    diagonalRisk (none :: I.map some) (fun i => i.elim D b) (fun i => i.elim 0 v)
        (fun i => i.elim (1-total I w) w) ≤
      diagonalRisk (none :: I.map some) (fun i => i.elim D b) (fun i => i.elim 0 v) u := by
  let W := fun (i : Option ι) => i.elim (1-total I w) w
  let costs := fun (i : Option ι) => i.elim D b
  have hw : Simplex (none :: I.map some) W := by
    constructor
    · intro i hi
      cases i with
      | none => change 0 ≤ 1-total I w; grind
      | some i => exact nw i (by simpa using hi)
    · simp [W, total, List.map_map, Function.comp_def]; grind
  have achieved : avg (none :: I.map some) W costs = B := by
    simpa [avg, W, costs, total, List.map_map, Function.comp_def] using bias
  apply diagonal_optimal _ costs _ W u (B*tau) hw feasible
  · intro i hi
    cases i with
    | none => change (0 : Rat) ≤ 0; decide
    | some i => exact Rat.le_of_lt (hv i (by simpa using hi))
  · rw [achieved]
    intro i hi
    cases i with
    | none =>
      change B*tau ≤ B*D+0*_
      have := Rat.mul_le_mul_of_nonneg_left ht hB
      grind
    | some i =>
      have mem : i ∈ I := by simpa using hi
      exact (threshold_coordinate _ _ _ _ _ hB (hv i mem) (kernel i mem)).1
  · rw [achieved]
    intro i hi
    cases i with
    | none => change 1-total I w = 0 ∨ B*D+0*_ = B*tau; rcases boundary with h | h <;> grind
    | some i =>
      have mem : i ∈ I := by simpa using hi
      exact (threshold_coordinate _ _ _ _ _ hB (hv i mem) (kernel i mem)).2

/-- A convex combination of signed errors in the rectangular uncertainty
set has exactly this worst-case squared bias (attained by choosing +b). -/
theorem box_bias (I : List ι) (w b err : ι → Rat) (hw : Simplex I w)
    (box : ∀ i ∈ I, -(b i) ≤ err i ∧ err i ≤ b i) :
    (avg I w err)^2 ≤ (avg I w b)^2 := by
  have hi := avg_le I w err b hw 0 (by intro i hi; have := (box i hi).2; grind)
  have lo := mono I (fun i => (-1)*(w i*b i)+0*(w i*b i)) (fun i => w i*err i) (by
    intro i hi
    have := Rat.mul_le_mul_of_nonneg_left (box i hi).1 (hw.pos i hi)
    grind)
  rw [linear] at lo
  unfold avg at *
  have prod := Rat.mul_nonneg
    (a := total I (fun i => w i*b i)-total I (fun i => w i*err i))
    (b := total I (fun i => w i*b i)+total I (fun i => w i*err i))
    (by grind) (by grind)
  grind

/-- Reconstruct the normalized residual bias and unused mass from the scalar
threshold. s_i is the positive-part score divided by noise variance. -/
theorem normalized_kernel (I : List ι) (D B : Rat) (b s : ι → Rat)
    (normal : B*(1+total I (fun i => (D-b i)*s i))=D)
    (w : ι → Rat) (weights : ∀ i ∈ I, w i=B*s i) :
    (1-total I w)*D+avg I w b=B ∧
    (1-total I w)*(1+total I (fun i => (D-b i)*s i))=1-avg I s b := by
  have hm : total I w = total I (fun i => B*s i+0*s i) := by
    apply Rat.le_antisymm <;> apply mono <;> intro i hi <;> rw [weights i hi] <;> grind
  rw [linear] at hm
  have sums : total I (fun i => (D-b i)*s i) = D*total I s-avg I s b := by
    have eqn : (fun i => (D-b i)*s i) = (fun i => D*s i+(-1)*(s i*b i)) := by funext; grind
    rw [eqn,linear]; unfold avg; grind
  constructor
  · apply anchored_normalizer I D B b w (fun i => (D-b i)*s i) normal
    intro i hi
    rw [weights i hi]; grind
  · have h := congrArg (fun z : Rat => z*total I s) normal
    change (B*(1+total I (fun i => (D-b i)*s i)))*total I s=D*total I s at h
    rw [sums] at *
    grind

/-- Weighted average of products factors when the two factors depend on
separate indices. This identifies the Gram matrix of prediction errors. -/
theorem gram_square (I : List ι) (w r : ι → Rat) :
    avg I w (fun i => avg I w (fun j => r i*r j)) = (avg I w r)^2 := by
  have scale (c : Rat) : avg I w (fun i => c*r i) = c*avg I w r := by
    have eqn : (fun i => w i*(c*r i)) = (fun i => c*(w i*r i)+0*(w i*r i)) := by
      funext; grind
    unfold avg; rw [eqn,linear]; grind
  have rows : (fun i => avg I w (fun j => r i*r j)) = (fun i => avg I w r*r i) := by
    funext i; rw [scale]; grind
  rw [rows,scale]; grind

/-- No bias or covariance estimator is needed when directly fitting mixtures
of a fixed list of predictors by their squared-loss Gram matrix. -/
theorem gram_oracle (I : List ι) (G H : ι → ι → Rat) (w u : ι → Rat)
    (hw : Simplex I w) (hu : Simplex I u) (e tol : Rat)
    (err : ∀ i ∈ I, ∀ j ∈ I, G i j ≤ H i j+e ∧ H i j ≤ G i j+e)
    (fit : avg I w (fun i => avg I w (H i)) ≤ avg I u (fun i => avg I u (H i))+tol) :
    avg I w (fun i => avg I w (G i)) ≤ avg I u (fun i => avg I u (G i))+2*e+tol := by
  have upper := avg_le I w (fun i => avg I w (G i)) (fun i => avg I w (H i)) hw e
    (fun i hi => avg_le I w (G i) (H i) hw e (fun j hj => (err i hi j hj).1))
  have lower := avg_le I u (fun i => avg I u (H i)) (fun i => avg I u (G i)) hu e
    (fun i hi => avg_le I u (H i) (G i) hu e (fun j hj => (err i hi j hj).2))
  grind

end RMA.Weights

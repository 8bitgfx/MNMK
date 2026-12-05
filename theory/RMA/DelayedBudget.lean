import Std

namespace RMA.DelayedBudget

local instance : Std.Associative (α := Rat) (· * ·) := ⟨Rat.mul_assoc⟩
local instance : Std.LeftIdentity (α := Rat) (· * ·) 1 := ⟨⟩
local instance : Std.LawfulLeftIdentity (α := Rat) (· * ·) 1 := ⟨Rat.one_mul⟩

/-- Frozen/served likelihood ratios for the two possible binary labels. -/
structure Ticket where
  zero : Rat
  one : Rat

def Ticket.ratio (t : Ticket) (label : Bool) := if label then t.one else t.zero
def Ticket.reserve (t : Ticket) := max t.zero t.one

/-- Product equivalent of settled excess loss plus pending reservations. -/
def upper (settled : Rat) (pending : List Ticket) :=
  settled * (pending.map Ticket.reserve).prod

/-- A feasible served probability under a multiplicative spend limit k. -/
def project (p proposed k : Rat) :=
  max (p/k) (min proposed (1-(1-p)/k))

theorem projection_safe (p proposed k : Rat) (hp : 0 < p ∧ p < 1) (hk : 1 ≤ k) :
    let q := project p proposed k
    0 < q ∧ q < 1 ∧ p/q ≤ k ∧ (1-p)/(1-q) ≤ k := by
  have pos : 0 < k := by grind
  let lo := p/k
  let rest := (1-p)/k
  have a : lo*k=p := Rat.div_mul_cancel (Rat.ne_of_gt pos)
  have b : rest*k=1-p := Rat.div_mul_cancel (Rat.ne_of_gt pos)
  have hlo : 0 < lo := Rat.lt_of_mul_lt_mul_right (c := k) (by grind) (Rat.le_of_lt pos)
  have hr : 0 < rest := Rat.lt_of_mul_lt_mul_right (c := k) (by grind) (Rat.le_of_lt pos)
  have ok : lo ≤ 1-rest := Rat.le_of_mul_le_mul_right (c := k) (by grind) pos
  let q := max lo (min proposed (1-rest))
  have lower : lo ≤ q := by dsimp [q]; grind
  have higher : q ≤ 1-rest := by dsimp [q]; grind
  have qpos : 0 < q := by grind
  have cpos : 0 < 1-q := by grind
  have d := Rat.mul_le_mul_of_nonneg_right lower (Rat.le_of_lt pos)
  have f := Rat.mul_le_mul_of_nonneg_right higher (Rat.le_of_lt pos)
  have div1 := Rat.div_mul_cancel (a := p) (Rat.ne_of_gt qpos)
  have div0 := Rat.div_mul_cancel (a := 1-p) (Rat.ne_of_gt cpos)
  change 0 < q ∧ q < 1 ∧ p/q ≤ k ∧ (1-p)/(1-q) ≤ k
  exact ⟨qpos, by grind, Rat.le_of_mul_le_mul_right (c := q) (by grind) qpos,
    Rat.le_of_mul_le_mul_right (c := 1-q) (by grind) cpos⟩

theorem issue (s budget : Rat) (pending : List Ticket) (t : Ticket)
    (room : upper s pending*t.reserve ≤ budget) :
    upper s (t::pending) ≤ budget := by
  simp only [upper,List.map_cons,List.prod_cons] at *
  grind

private theorem prod_pos (xs : List Ticket) (h : ∀ t ∈ xs, 0 < t.reserve) :
    0 < (xs.map Ticket.reserve).prod := by
  induction xs with
  | nil => decide
  | cons t xs ih => exact Rat.mul_pos (h t (by simp)) (ih (by grind))

/-- Removing any outstanding ticket replaces its reservation by its realized
likelihood ratio. Splitting the list allows arbitrary settlement order. -/
theorem settle (s : Rat) (left right : List Ticket) (t : Ticket) (y : Bool)
    (hs : 0 ≤ s) (positive : ∀ a ∈ left++right, 0 < a.reserve) :
    upper (s*t.ratio y) (left++right) ≤ upper s (left++t::right) := by
  have prod := prod_pos (left++right) positive
  have ratio : t.ratio y ≤ t.reserve := by cases y <;> simp [Ticket.ratio,Ticket.reserve] <;> grind
  have coef := Rat.mul_nonneg hs (Rat.le_of_lt prod)
  have bound := Rat.mul_le_mul_of_nonneg_right ratio coef
  simp only [upper,List.map_append,List.prod_append,List.map_cons,List.prod_cons] at *
  grind

/-- Admissible histories: settle the stored ticket exactly once at its current
position, or atomically reserve a new one when there is sufficient room. -/
inductive Reachable (cap : Rat) : Rat → List Ticket → Prop where
  | start (cap_ok : 1 ≤ cap) : Reachable cap 1 []
  | add {s pending} (prev : Reachable cap s pending) (t : Ticket)
      (h0 : 0 < t.zero) (h1 : 0 < t.one) (room : upper s pending*t.reserve ≤ cap) :
      Reachable cap s (t::pending)
  | resolve {s left right t} (prev : Reachable cap s (left++t::right)) (y : Bool) :
      Reachable cap (s*t.ratio y) (left++right)

theorem ledger_invariant {cap s : Rat} {pending : List Ticket}
    (trace : Reachable cap s pending) :
    0 < s ∧ (∀ t ∈ pending, 0 < t.zero ∧ 0 < t.one) ∧ upper s pending ≤ cap := by
  induction trace with
  | start h => exact ⟨by decide, by simp, by simpa [upper] using h⟩
  | add prev t h0 h1 room ih =>
    exact ⟨ih.1, by intro x hx; rcases List.mem_cons.mp hx with rfl | h;
                    exact ⟨h0,h1⟩; exact ih.2.1 x h, issue _ _ _ _ room⟩
  | @resolve s left right t prev y ih =>
    have stored := ih.2.1 t (by simp)
    have remain : ∀ a ∈ left++right, 0 < a.zero ∧ 0 < a.one := by
      intro a ha
      apply ih.2.1
      simp at ha ⊢
      grind
    have rp : 0 < t.ratio y := by cases y <;> simp [Ticket.ratio] <;> grind
    have lower := settle s left right t y (Rat.le_of_lt ih.1) (by
      intro a ha
      have := (remain a ha).1
      unfold Ticket.reserve
      grind)
    exact ⟨Rat.mul_pos ih.1 rp, remain, Rat.le_trans lower ih.2.2⟩

theorem settled_budget {cap s : Rat} (trace : Reachable cap s []) : s ≤ cap := by
  simpa [upper] using (ledger_invariant trace).2.2

/-- Numeric refinement of the settlement step. If the old bound dominates
the exact account, replacing a reservation by the realized ratio contracts
both. Rounding upward within the old cap preserves domination. -/
theorem rounded_settlement (exact bound charged used rounded cap : Rat)
    (dom : exact ≤ bound) (pos : 0 < charged) (nonneg : 0 ≤ used)
    (up : bound*(used/charged) ≤ rounded) (cap_ok : rounded ≤ cap) :
    exact*(used/charged) ≤ cap := by
  have cancel := Rat.div_mul_cancel (a := used) (Rat.ne_of_gt pos)
  have h : 0 ≤ used/charged := Rat.le_of_mul_le_mul_right (c := charged) (by grind) pos
  exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right dom h) (Rat.le_trans up cap_ok)

/-- Every assignment of labels to the outstanding tickets respects the cap,
even if those labels never actually arrive. -/
theorem every_completion {cap s : Rat} {pending : List Ticket}
    (trace : Reachable cap s pending) (outcome : Nat → Bool) :
    s*(pending.zipIdx.map fun (t,i) => t.ratio (outcome i)).prod ≤ cap := by
  have inv := ledger_invariant trace
  have compare (xs : List Ticket) (offset : Nat) (ok : ∀ t ∈ xs, 0 < t.zero ∧ 0 < t.one) :
      ((xs.zipIdx offset).map (fun (t,i) => t.ratio (outcome i))).prod ≤ (xs.map Ticket.reserve).prod := by
    induction xs generalizing offset with
    | nil => change (1 : Rat) ≤ 1; decide
    | cons t xs ih =>
      have ht := ok t (by simp)
      have tail := ih (offset+1) (by grind)
      have reserves := prod_pos xs (by
        intro a ha; have := (ok a (by simp [ha])).1; unfold Ticket.reserve; grind)
      have rp : 0 ≤ t.ratio (outcome offset) := by cases outcome offset <;> simp [Ticket.ratio] <;> grind
      have upper : t.ratio (outcome offset) ≤ t.reserve := by
        cases outcome offset <;> simp [Ticket.ratio,Ticket.reserve] <;> grind
      exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left tail rp)
        (Rat.mul_le_mul_of_nonneg_right upper (Rat.le_of_lt reserves))
  exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (compare pending 0 inv.2.1)
    (Rat.le_of_lt inv.1)) inv.2.2

/-- For squared loss the exact excess is affine in y. On a known bounded
outcome interval, reserving the worse endpoint covers every outcome. -/
theorem bounded_squared_charge (p q lo hi y : Rat) (range : lo ≤ y ∧ y ≤ hi) :
    (q-y)^2-(p-y)^2 ≤ max ((q-lo)^2-(p-lo)^2) ((q-hi)^2-(p-hi)^2) := by
  have left := Std.left_le_max (a := (q-lo)^2-(p-lo)^2) (b := (q-hi)^2-(p-hi)^2)
  have right := Std.right_le_max (a := (q-lo)^2-(p-lo)^2) (b := (q-hi)^2-(p-hi)^2)
  by_cases step : p ≤ q
  · have := Rat.mul_nonneg (a := q-p) (b := y-lo) (by grind) (by grind)
    grind
  · have := Rat.mul_nonneg (a := p-q) (b := hi-y) (by grind) (by grind)
    grind

end RMA.DelayedBudget

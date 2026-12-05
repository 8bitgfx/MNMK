import Lean
import RMA

/-!
Checks every theorem in the `RMA` module, private and generated ones included.

It fails if the module declares an `axiom`, or if any theorem depends on an axiom
other than Lean's three standard ones (`propext`, `Classical.choice`,
`Quot.sound`). A `sorry` shows up as the axiom `sorryAx`, so an unfinished proof
fails this check. Unlike `Audit.lean`, the list of theorems is not written by
hand, so a newly added theorem is checked automatically.
-/

open Lean Elab Command

private def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

elab "#check_all_proven " mod:ident : command => do
  let env ← getEnv
  let some modIdx := env.getModuleIdx? mod.getId
    | throwError "module {mod.getId} is not imported"
  let mut checked : Nat := 0
  let mut publicNames : Array Name := #[]
  let mut problems : Array String := #[]
  for (name, info) in env.constants.toList do
    unless env.getModuleIdxFor? name == some modIdx do continue
    match info with
    | .axiomInfo _ => problems := problems.push s!"{name} is declared as an axiom"
    | .thmInfo _ =>
      checked := checked + 1
      let generated := match name with
        | .str _ s => s.startsWith "eq_"
        | _ => false
      unless name.isInternal || generated do publicNames := publicNames.push name
      let axioms ← collectAxioms name
      let extra := axioms.filter (fun a => !standardAxioms.contains a)
      unless extra.isEmpty do
        problems := problems.push s!"{name} depends on {extra.toList}"
    | _ => pure ()
  unless problems.isEmpty do
    throwError "Unproven or non-standard results in {mod.getId}:\n{String.intercalate "\n" problems.toList}"
  if publicNames.isEmpty then
    throwError "no public theorems found in {mod.getId}"
  let sorted := publicNames.qsort (fun a b => a.toString < b.toString)
  logInfo m!"All {checked} theorems in {mod.getId} are fully proven ({sorted.size} public). Axioms used: only propext, Classical.choice, Quot.sound.\n{String.intercalate "\n" (sorted.toList.map toString)}"

#check_all_proven RMA
#check_all_proven RMA.Disagreement
#check_all_proven RMA.Recency

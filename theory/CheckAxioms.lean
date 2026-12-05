import Lean
import RMA

/-!
Checks every theorem defined in the `RMA` library: the root module `RMA` and every
module under it (`RMA.Design`, `RMA.Weights`, ...), private and generated ones included.

It fails if any of those modules declares an `axiom`, or if any theorem depends on
an axiom other than Lean's three standard ones (`propext`, `Classical.choice`,
`Quot.sound`). A `sorry` shows up as the axiom `sorryAx`, so an unfinished proof
fails this check. Theorems and modules are found automatically, so new ones are
checked without editing this file. A module is only seen if `RMA.lean` imports it;
CI separately checks that every file under `RMA/` is imported.
-/

open Lean Elab Command

private def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

elab "#check_all_proven " lib:ident : command => do
  let env ← getEnv
  let root := lib.getId
  let inLibrary (mod : Name) : Bool := root.isPrefixOf mod
  let modules := env.header.moduleNames.filter inLibrary
  if modules.isEmpty then
    throwError "no module named {root} or {root}.* is imported"
  let mut checked : Nat := 0
  let mut publicNames : Array Name := #[]
  let mut problems : Array String := #[]
  for (name, info) in env.constants.toList do
    let some idx := env.getModuleIdxFor? name | continue
    unless inLibrary env.header.moduleNames[idx.toNat]! do continue
    match info with
    | .axiomInfo _ => problems := problems.push s!"{name} is declared as an axiom"
    | .thmInfo _ =>
      checked := checked + 1
      let generated := match name with
        | .str _ s => s.startsWith "eq_"
        | _ => false
      unless name.isInternal || generated || (← getEnv).isProjectionFn name do publicNames := publicNames.push name
      let axioms ← collectAxioms name
      let extra := axioms.filter (fun a => !standardAxioms.contains a)
      unless extra.isEmpty do
        problems := problems.push s!"{name} depends on {extra.toList}"
    | _ => pure ()
  unless problems.isEmpty do
    throwError "Unproven or non-standard results in {root}:\n{String.intercalate "\n" problems.toList}"
  if publicNames.isEmpty then
    throwError "no public theorems found in {root}"
  let sorted := publicNames.qsort (fun a b => a.toString < b.toString)
  let mods := String.intercalate ", " (modules.toList.map toString)
  logInfo m!"All {checked} theorems in {modules.size} modules ({mods}) are fully proven ({sorted.size} public). Axioms used: only propext, Classical.choice, Quot.sound.\n{String.intercalate "\n" (sorted.toList.map toString)}"

#check_all_proven RMA

"""Check that every Lean file, theorem and documentation reference is connected.

Usage: python check_wiring.py check.txt
where check.txt is the output of `lake env lean CheckAxioms.lean`.

1. Every .lean file under RMA/ is reachable by imports from RMA.lean.
   An unimported file is never built or checked, so a `sorry` in it would pass.
2. Audit.lean pins exactly the public theorems CheckAxioms found, no more, no less.
3. Every theorem the docs cite exists in the Lean file they link to,
   and every linked .lean file exists.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
problems = []


def module_path(module):
    return HERE / (module.replace(".", "/") + ".lean")


# 1. Import reachability from the library root.
reachable, todo = set(), ["RMA"]
while todo:
    mod = todo.pop()
    if mod in reachable:
        continue
    reachable.add(mod)
    path = module_path(mod)
    if not path.exists():
        problems.append(f"{mod} is imported but {path.relative_to(HERE)} does not exist")
        continue
    todo += re.findall(r"^import\s+(RMA(?:\.\w+)+)\s*$", path.read_text(encoding="utf-8"), re.M)
for path in sorted((HERE / "RMA").rglob("*.lean")):
    mod = ".".join(path.relative_to(HERE).with_suffix("").parts)
    if mod not in reachable:
        problems.append(f"{path.relative_to(HERE)} is not imported from RMA.lean, so it is never built or checked")

# 2. Audit.lean lists exactly the public theorems.
lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
if not lines or not lines[0].startswith("All "):
    problems.append("CheckAxioms output is missing or did not pass")
found = {line.strip() for line in lines[1:] if line.strip()}
audited = set(re.findall(r"^#print axioms\s+(\S+)", (HERE / "Audit.lean").read_text(encoding="utf-8"), re.M))
for name in sorted(found - audited):
    problems.append(f"{name} is a public theorem but is not pinned in Audit.lean")
for name in sorted(audited - found):
    problems.append(f"Audit.lean pins {name}, which is not a public theorem")

# 3. Documentation references. Lowercase identifiers in link text are theorem names;
#    capitalized link text such as [Proofs](RMA/Weights.lean) is ordinary prose.
short_names = {n.rsplit(".", 1)[-1] for n in found}
theorem_re = re.compile(r"^\s*(?:private\s+)?theorem\s+(\w+)", re.M)
for doc in [HERE / "README.md", HERE / "design-bounds.md", HERE / "forecast-disagreement.md", HERE.parent / "README.md"]:
    text = doc.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)#\s]+\.lean)\)", text):
        if not (doc.parent / target).exists():
            problems.append(f"{doc.relative_to(HERE.parent)} links to missing {target}")
    for name, target in re.findall(r"\[([a-z]\w*)\]\(([^)#\s]+\.lean)\)", text):
        path = doc.parent / target
        if path.exists() and name not in theorem_re.findall(path.read_text(encoding="utf-8")):
            problems.append(f"{doc.relative_to(HERE.parent)} cites {name} in {target}, but that file has no such theorem")
    for name in re.findall(r"\[(\w+)\](?!\()", text):
        if "_" in name and name not in short_names:
            problems.append(f"{doc.relative_to(HERE.parent)} cites [{name}], which is not a public theorem")

if problems:
    print("Lean wiring problems:\n" + "\n".join(f"- {p}" for p in problems))
    sys.exit(1)
print(f"Wiring OK: {len(reachable)} modules reachable from RMA.lean, "
      f"{len(found)} public theorems all pinned in Audit.lean, doc references resolve.")

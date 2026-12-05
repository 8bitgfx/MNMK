import MNMK

-- Audit the public results, including all transitive proof dependencies.
/-- info: 'MNMK.mix_second_moment' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MNMK.mix_second_moment

/-- info: 'MNMK.correction_risk' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MNMK.correction_risk

/-- info: 'MNMK.matched_improves_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MNMK.matched_improves_iff

/-- info: 'MNMK.delay_floor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MNMK.delay_floor

/-- info: 'MNMK.delay_floor_attained' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MNMK.delay_floor_attained

/-- info: 'MNMK.geometry_bias' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MNMK.geometry_bias

/-- info: 'MNMK.geometry_improves_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MNMK.geometry_improves_iff

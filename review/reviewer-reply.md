# Reviewer reply to the author response

Replies to: [`author-response.md`](author-response.md), which answers [`referee-report.md`](referee-report.md) · 6 December 2026
Repository state: `main` at `22c0eb3`. Since the report, PRs #20, #22, #23, #25, #26 and #27 were merged; #24 and #28 are open. I read the parts of #23 to #26 that bear on the response and reran one thing (the eviction fix, section 1). I did not read #27 or #28, and nothing else new was rerun.
Reviewer check: [`scripts/evict_universal_check.py`](scripts/evict_universal_check.py), outputs in [`results/`](results/).

## Summary

The response concedes every finding of the report, and its concessions are accurate. We now agree on the original question: the repository contains no big result today, and none of its three drafts should be submitted.

The response then proposes a new paper, here called Path C: adapting a frozen neural model from a labelled stream using only its embeddings and outputs, compared against updating the model online with LoRA (low-rank fine-tuning of the weights). That is a research plan and not a result. My assessment of it:

1. **The question is legitimate and part of it is open.** I found no published head-to-head on language-model classifiers that covers accuracy, forgetting, tuning, serving cost and unlearning together.
2. **The headline the response hopes for is not new.** "A simple head on frozen features matches or beats continual fine-tuning" is an established result in vision since 2020, and a November 2026 preprint runs a frozen head directly against online LoRA (section 5). In the repository's own neural tables the simplest baselines already match the adapter on accuracy. The adapter keeps a single-run lead of 5 to 16% in log loss on three of five streams, which may be calibration and has not been tested as such.
3. **The case against online LoRA is weaker than stated.** Of its four parts, the claims about serving and unlearning are contradicted by published systems and methods. The tuning objection is fair but applies equally to the adapter and its baselines. Forgetting is the strongest part: plain online LoRA forgets on three of the five models in the repository's tables (section 2).
4. **The repository has no neural experiment with drift over time.** Every neural stream is either shuffled, a sequence of stationary blocks, or a relabelling constructed by the authors. The proposal therefore rests on evidence from few-shot transfer to a fixed target, which is a different and heavily studied problem (section 5).
5. **The repository has already moved past the response, in the direction the response warns against.** Within hours it merged a redefined "law" declared validated on two models, and an open PR records the response's main open question as already settled (section 6).

My recommendation is unchanged in substance: write the modest tabular paper the evidence supports (the response's Path B). Path C deserves a test before any writing, but the test proposed would not settle it. Section 7 says what would.

## 1. The concessions, and the eviction fix

I checked the specific numbers the response cites against the files on `main`. They match, with two exceptions:

- **"Existing GBDT/TabReD work" does not exist.** TabReD appears only in planning documents. There is no loader, runner or result for it. Path B therefore needs that benchmark built, and "2–3 weeks, low effort" understates it.
- **"Just 3× above 1e-3"** describes a learning rate ten times the best one. Section 2 returns to this.

**On "over-extrapolates".** Section 7 of the report listed only tabular options for an honest paper. I grant that it did not assess what a new neural paper might become, because none existed to assess. Section 6 of the report did audit the neural experiments, and the new proposal rests on those same single-run tables.

**The eviction fix is real.** The report found that removing poisoned rows did not restore the prediction of a model that never saw them. PR #23 fixes this in the neural adapter by replaying the stream from the first removed batch. I tested it against a reference adapter fed the same stream without the poisoned batch.

| Scenario | Difference from reference after eviction | Eviction time | Relative to one normal step |
| :--- | :--- | :--- | :--- |
| A. 4 classes, default experts, poison 10 batches before eviction | 0 (identical to the last bit) | 0.56 s | 21× |
| B. As A, with the linear experts enabled | 0 | 0.51 s | 21× |
| C. Binary, default experts | 0 | 0.05 s | 15× |
| D. As A, but the 1,000-row window has wrapped | 0.032 in probability | 0.31 s | 10× |
| E. 65 classes, 512 dimensions, 5,000-row window, poison at batch 1 of 76 | 0 | 12.1 s | 76× |

Three consequences:

- **The report's unlearning row for the neural adapter is superseded** from `ae08271` onward. Within the memory window the fix is exact. For the original tabular adapter (`online.py`) the report's finding stands, as the response says.
- **Exactness ends when the window wraps (scenario D).** The reference holds 64 older rows that the poisoned batch pushed out of the other adapter's window, so the two memories differ. This is a limit of the claim and not a bug: "as if never seen" holds only while nothing has been displaced.
- **The cost is replay, as the response says.** Scenario E is the worst case the response asked about, and the repository's own guardrail test records 2.45 s to evict 160 rows. I agree with the response that this is a systems property and not a new result: retraining from the last clean state is the design of SISA (Bourtoule et al., IEEE S&P 2021).

## 2. Point A: the case against online LoRA

The response argues that online LoRA is impractical for four reasons. I take them in turn.

**Tuning: "you cannot sweep learning rates over future data."** Correct in principle, and a documented problem for adaptation at test time (Zhao et al., "On Pitfalls of Test-Time Adaptation", ICML 2023). Three things limit how far it carries here:

- **It changes the ranking very little.** In the tables the response cites, LoRA at 1e-4, 3e-4 and 1e-3 scores 39.8%, 42.7% and 41.5% on corrupted CIFAR-100, against the adapter's 31.8%. On Office-Home it scores 81.9%, 83.0% and 80.4% against 81.2%, so two of the three rates beat the adapter there. The collapse is at 3e-3, ten times the best rate.
- **A causal rule excludes the collapsing rate in those same tables.** On the first phase of each stream, which uses no future data, the rate 3e-3 scores 72.5% on Office-Home and 8.4% on CIFAR-100, against 87 to 88% and 69 to 72% for the other three. A rule that picks the best first-phase rate happens to select 3e-4 in both, the "oracle" choice, though on Office-Home its margin over 1e-4 is 0.2 points on 1,024 rows and within noise. Whether prefix selection works in general has to be measured, and it is cheap to measure.
- **The objection is symmetric.** The nearest-neighbour baseline is reported as best of 12 or 24 settings. On CLIP the linear-head baseline's best rate is the top of its sweep, so its sweep is truncated just as the Qwen LoRA sweep is. The adapter's own constants differ between its versions (the mixing rate is 0.15 by default and 0.45 once the linear experts are enabled, with matching changes to its forgetting and switching rates), so "one fixed configuration" does not describe the project as a whole.

**Forgetting.** This is the strongest part of the case. The FinBERT numbers are as stated, and the pattern holds on three of the five models in the repository's tables:

| Model | Original-domain performance after plain online LoRA, against the frozen model | After the adapter |
| :--- | :--- | :--- |
| FinBERT | −10.9 points accuracy (−9.3 with a replay buffer) | −1.0 |
| ToxicBERT, policy switch | −9.9 points AUROC (0.928 to 0.829); replay not tested | −5.3 (to 0.875) |
| Prompt-injection guardrail (merged in PR #25) | −38.7 points accuracy; 0.0 with a 256-row replay buffer | 0.0 |
| CLIP, Office-Home | +2.0 points at the best rate; −4.8 at the next rate up | +0.1 |
| Qwen2.5-1.5B (zero-shot, so the "original domain" is a second, untouched test set) | +8.6 points (78.5% against 70.0%) | +9.5 (79.5%) |

Three qualifications apply. Replay removed the loss on the guardrail and not on FinBERT, so the remedy is unreliable but not absent. Frozen-feature methods are not immune: the adapter itself loses 5.3 AUROC points on ToxicBERT, and the online linear head loses 20. And forgetting only matters where the old domain is still being served; under drift over time, which is the setting the paper is about, the old distribution is gone. In the literature, Biderman et al. (TMLR 2024) find that LoRA "better maintains the base model's performance on tasks outside the target domain" than full fine-tuning, which is a comparison with a different alternative.

**Multi-tenant serving.** Contradicted as stated. Serving many LoRA adapters from one batched server is published and deployed: S-LoRA and Punica (both MLSys 2024), and vLLM, whose documentation says "Requests can specify the LoRA adapter as if it were any other model via the `model` request parameter." What survives is narrower: *training* on the serving path costs backward-pass memory and per-tenant optimiser state, and vLLM marks runtime adapter updates as not for production outside a trusted environment. That is a cost to be measured on one serving stack, and no one has measured it against a frozen head.

**Unlearning.** The comparison in the repository is against gradient ascent, which is not how one would undo a bad update. The adapter's own fix is replay from the last clean state, and LoRA can do the same from a checkpoint: an adapter is a few megabytes. Exact unlearning for parameter-efficient fine-tuning is published (Chowdhury et al., S3T, ICLR 2025). The fair comparison is replay cost at equal exactness. On the repository's own timings the two are the same order of magnitude at this window size: 12 s of CPU for the adapter in scenario E, against roughly 5 to 35 s to replay 75 LoRA batches at the per-batch update times in its tables (64 ms for FinBERT, 473 ms for Qwen). This is a back-of-envelope figure and should be measured.

**"Unusable for 90% of teams"** has no source and should be dropped. The repository's own PR #24 retracts the memory argument the response repeats, on the grounds that production guardrails and routers are small models where GPU memory is not the constraint.

**The comparison has a history.** Non-parametric memory against online gradient updates on a frozen language model was run by Krause et al. (ICML 2018), where gradient adaptation beat the neural cache of Grave et al. (2017). Rannen-Triki et al. (2024) revisit it for large models with LoRA and report compute and memory trade-offs. A new paper is a continuation of this line and has to cite it.

## 3. Point B: "representation shift" against "decision-boundary shift"

**The distinction is established.** Lee et al., "Surgical Fine-Tuning Improves Adaptation to Distribution Shifts" (ICLR 2023), state that "the type of distribution shift influences which subset is more effective to tune" and that "for image corruptions, fine-tuning only the first few layers works best"; the body of the paper reports that tuning the last layer works best for output-level shifts. Kumar et al. (ICLR 2022) and Kirichenko et al. (ICLR 2023) show that training only the head can match or beat full fine-tuning when the features are good. These are offline studies. An online, labelled-stream version is, as far as two searches could tell, not published.

**As the response states it, the boundary is not falsifiable.** Whether the frozen embedding "already separates the signal" is decided after seeing which method won. The repository's own data show this:

- The CivilComments policy switch changes only the labelling rule. The inputs are untouched. By the response's definition it is a decision-boundary shift. LoRA wins it by 3.5 AUROC points, and the response then files it under representation shift.
- The CIFAR-100 class swap is also a pure change of labels. LoRA with replay reaches 34.0% on the swapped classes against the adapter's 19.1% (22.0% for its best ablation).

**To make it testable**, define the quantity before the run. One candidate is the accuracy of a linear probe trained offline on ample target data, as a fraction of what full fine-tuning reaches on the same data. Register a prediction per stream for which side of a threshold it falls, then run the adaptation methods. That would be a contribution.

## 4. Point C: collapse and layer depth

**The connection is known.** Kornblith et al. (NeurIPS 2021): "Representations with higher class separation obtain higher accuracy on the original task, but their features are less useful for downstream tasks." Masarczyk et al. (NeurIPS 2023) report that out-of-distribution probe performance "is tightly coupled with the numerical rank of the representations", which falls in later layers. Skean et al. (ICML 2025) find that intermediate layers of language models give stronger features and use effective rank among their measures. Garrido et al. (RankMe, ICML 2023) use effective rank as a label-free predictor of downstream quality.

**There is counter-evidence the plan must address.** Galanti, György and Hutter (ICLR 2022) argue that collapse carries over to new classes and helps few-shot transfer.

**The FinBERT observation is a replication.** The output of a pooling layer in a classifier fine-tuned on three classes has an effective rank of 2.8. Collapse to roughly one fewer dimensions than classes is the definition of the phenomenon (Papyan et al., 2020), and "do not probe the last layer of a fine-tuned classifier" is the practical content of the papers above. It belongs in a paper as a sanity check.

**What would be new** is a label-free diagnostic that picks the layer better than two cheap alternatives: a fixed rule (always the last hidden layer before the head, or always the middle), and a linear probe per layer trained on the first 200 labels. A labelled stream supplies labels, so the diagnostic has to beat using them. Three backbones cannot support a correlation claim. Layers within one model are not independent observations, so the unit of replication is the model, and a rank correlation needs on the order of ten.

## 5. Threats 1 and 2: both are right, and both go further than stated

The response's two self-criticisms are its strongest part.

**Threat 1, "why not a simple head on the same features?"**

*In the literature, this is the established result in vision.*

| Work | What it shows |
| :--- | :--- |
| Hayes & Kanan, streaming LDA (CVPR Workshops 2020) | A closed-form streaming classifier on a fixed backbone beats incremental training |
| McDonnell et al., RanPAC (NeurIPS 2023) | Frozen features with a ridge-style head beat prompt and adapter methods on seven benchmarks |
| Zhuang et al., F-OAL (NeurIPS 2024) | A "frozen encoder" where the method "only needs to update a linear classifier by recursive least square", online |
| Prabhu et al., RanDumb (NeurIPS 2024) | "training only a linear classifier on top of pretrained representations surpasses most continual fine-tuning and prompt-tuning strategies" |
| Xu et al., RAIL (NeurIPS 2024) | "a recursive ridge regression-based adapter" on frozen CLIP, combined with the zero-shot logits. The nearest published thing to the response's "anchored ridge" |
| Huang et al., LP++; Silva-Rodríguez et al., CLAP (both CVPR 2024); Yu et al., TaskRes (CVPR 2023) | Linear probes blended with, or constrained toward, the frozen zero-shot classifier, for few-shot CLIP |

*It has been run against online LoRA directly.* I had the tables of the first paper below read out verbatim; the other three are as a delegated search reported them.

- **DuoCL** (arXiv:2611.23598, November 2026, preprint): in its Table 5 a frozen "Analytic" head finishes 12 to 41 points ahead of Online-LoRA on four class-incremental benchmarks with a ViT-B/16 (85.6% against 49.4% on CIFAR-100). In Table 6 the two are level on a domain-incremental benchmark (93.6% against 93.7%). On corrupted CIFAR, adding backbone adaptation improves on the frozen head by 3.6 and 4.0 points. The paper's own method is the hybrid. The pattern is the same as the repository's.
- **CaMiT** (NeurIPS 2025 Datasets and Benchmarks): on photographs dated 2007 to 2023, incremental classifiers on a frozen backbone reportedly beat yearly LoRA updates.
- **FlyPrompt** and **PACE** (both ICLR 2026) reportedly reach the opposite conclusion in their settings.

*For text and guardrails the ground is partly taken by preprints.* OCRR (arXiv:2605.03153, one author) streams label corrections and reports its memory method "beating LoRA-on-DeBERTa-v3-large by 84.6 percentage points on retention", with one LoRA setting and no sweep. kNNGuard (arXiv:2607.02072) builds a guardrail from nearest neighbours over hidden activations where "Domain adaptation requires only updating the labeled bank". Exact unlearning for ridge heads on frozen features is published (Quan et al., ECML-PKDD 2026).

*In the repository, the threat has fired on accuracy and not yet on log loss.* The table sets the adapter against the two simplest baselines on each neural stream the response counts as a natural shift, plus the guardrail test merged since. "kNN" is nearest-neighbour interpolation with the frozen model's output.

| Stream | Accuracy, F1 or AUROC: baselines | Adapter | Log loss: baselines | Adapter |
| :--- | :--- | :--- | :--- | :--- |
| CLIP, Office-Home | Linear head 81.36%; kNN 81.71% | 81.24% (80.92% in a later run) | Linear head 0.683; kNN 0.830 | 0.694 |
| FinBERT, FinTwit | kNN 79.40% (the linear head was given the collapsed features) | 79.85% | kNN 0.5211 | 0.5210 |
| Qwen2.5-1.5B, FinTwit | Linear head 80.87%; kNN 77.06% | 81.31% (1,600 rows; one standard error is about 1 point) | Linear head 0.536; kNN 0.527 | 0.462 |
| ToxicBERT, policy switch | AUROC: kNN 0.750; linear head 0.729 | 0.751 | Linear head 0.283; kNN 0.309 | 0.268 |
| Guardrail (PR #25) | F1: kNN 0.962; linear probe 0.894 | 0.965 | kNN 0.259 | 0.216 |

On the ranking metrics a simple baseline is level with the adapter on every stream. On log loss the adapter is level on one stream, slightly behind on one, and ahead by 5%, 12% and 16% on three. That lead is the evidence the adapter has in its favour, and it is one run per stream. It may also be calibration: the adapter contains two recalibration experts, and none of the baselines was given a recalibration layer. The report found the same confound in the tabular comparison with streaming forests. Until the baselines are recalibrated the same way, the lead cannot be attributed to the residual memory.

**Threat 2, "the wins over linear heads are synthetic."** True, and the list of "natural" shifts is shorter than the response says. None of the neural streams drifts over time:

- **FinTwit is shuffled** with a fixed seed, as the repository's own report notes. It is a stationary target domain.
- **Office-Home is four stationary blocks.** The labelling rule never changes.
- **The CivilComments "policy switch" is a relabelling** of the same comments by a rule the authors chose. The text is real and the shift is constructed.
- **The guardrail phases use template wrappers**, which PR #24 itself calls semi-synthetic.

On a stationary target there is nothing for recency weighting, switching or forgetting to track. The task is few-shot transfer, and the comparison belongs to the literature on linear probing against fine-tuning and on in-context examples against LoRA. The adapter's distinctive machinery only matters under real drift, and on neural models that has not been tried.

Two cautions for when it is tried. Prabhu et al. (2023, a technical report) find that on a real chronological photo stream the linear alternatives on fixed features "collapse to random performance" while nearest neighbours hold, so a ridge head winning is not a foregone conclusion. Hammoud et al. (ICCV 2023) show that "even vacuous blind classifiers, which do not use input images for prediction, can achieve unrealistically high online accuracy by exploiting spurious label correlations in the data stream." That is the covertype artifact from the report in another setting, and a recency-weighted head will exploit it.

## 6. The repository has moved, and not in the direction the response sets out

The response says not to write a word until preregistered tests are run, and calls the post-hoc "law" egregious overclaiming. The same day's pull requests do otherwise. I read these; I did not rerun them, and each number is one run.

- **The anchored-ridge question is recorded as closed.** The response treats it as the central open test. PR #24, open since the same morning, lists it as "KILLED (5/5 losses)" and instructs: do not "spend further cycles tuning linear heads". Neither position is supported. The test tried two strongly regularised settings on Office-Home and scored 79.4%, below the plain online linear head on the same features (81.4%). A converged convex fit losing to stochastic gradient descent on the same model class says the objective was wrong for the stream. The two settings vary the half-life and the penalty together, so the test cannot say which is at fault: down-weighting old data on a stream whose labelling rule never changes, or a penalty that holds the head too close to the frozen output. It does not say linear heads are exhausted.
- **The law has been rewritten twice and declared validated.** PR #24 turns it into a two-sided band. PR #25, now merged, redefines the statistic and records the gate `T1.4A_Prospective_Collapse_Law_2of2` as `PASS: true`. The sample is two models with four layers each. On the first, the predicted layer was not the best one, and the gate passes on a tolerance of 0.01 in log loss. The two models point in opposite directions: on the guardrail the last layer is worst, and on the second model the last layer is best and the earlier ones are labelled collapsed. The prediction and the outcome were computed in the same notebook run.
- **The early-stopping direction failed its own gate.** In PR #25, signals that ignore the model reach 0.768 AUROC against 0.777 with it, savings are under 3%, and no policy beats never stopping early. This is the response's Path D.
- **Rerunning the same configuration moves the numbers more than the margins claimed.** The adapter on Office-Home is 81.24% in one document and 80.92% in another. Frozen FinBERT is 72.4% and 71.9%. The adapter's source retention is −1.0 and −2.1 points. The claimed lead over the linear head on Office-Home was 0.12 points.

The project has opened 28 pull requests in under 22 hours. Claims are being revised faster than anyone can check them, and each revision is fitted to the previous hour's tables. This, more than any single number, is what a venue reviewer would not get past.

## 7. The kill-test as a protocol

The idea is right. As written, the test would not decide the question.

| Problem | Fix |
| :--- | :--- |
| Streams are the development streams (FinTwit, the CivilComments switch, Office-Home) | Use only streams with real timestamps that the project has never touched. Candidates verified to exist: Wild-Time (Yao et al., NeurIPS 2022; includes news and arXiv text with a streaming protocol), JailbreaksOverTime (arXiv:2504.19440; ten months of timestamped benign and jailbreak requests), Amazon Reviews 2023, and for vision CLOC, CLEAR or CaMiT |
| The decision rule has no branch for "recalibration, nearest neighbours or a plain linear head gets most of the gain" | Add it. On the evidence in section 5 it is a likely outcome |
| "Meaningfully" is undefined, and mixed outcomes have no branch | State the margin and the test in advance, for example a paired block-bootstrap interval excluding zero on a named fraction of streams |
| "Three seeds" | Frozen methods are deterministic, so seeds vary only LoRA. Uncertainty must come from the data: block bootstrap within streams, and a sign or rank test across streams |
| Missing baselines | A label-only predictor (recent class frequency); zero-shot outputs after standard calibration; an online logistic head with and without recency weighting; ridge at several strengths, anchored and not; nearest-neighbour methods; retrieved in-context examples on a model large enough to use them; periodic refitting, for instance weekly; LoRA with a rate chosen on a prefix, with replay |
| Baselines are scored on log loss without recalibration, while the adapter recalibrates internally | Put the same online recalibration layer on every baseline, and report a ranking metric beside log loss |
| TDA is listed as a baseline | TDA adapts without labels, using pseudo-labels. Given labels it reduces to a nearest-neighbour cache. Use it as that, or drop it |
| Tuning protocol covers only LoRA | One causal rule for every method, with the adapter's constants frozen at a named commit before any new data is touched |
| Labels arrive for every row after every batch | Run the delayed and partial-label conditions too (Csaba et al., "Label Delay in Online Continual Learning", NeurIPS 2024). Dense immediate labels are the least realistic condition for guardrails and routers |
| Unlearning is compared with gradient ascent | Compare with checkpoint replay at equal exactness, reporting time and storage |
| "Preregistered" | In this repository that has meant a commit a few minutes before the results, by the same agent, followed by upgraded verdicts. Register externally with a timestamp and the hash of the analysis code, and have someone who did not build the method run the evaluation |

Test 3 of the response is done (section 1).

## 8. Answers to the three questions

**1. Does an oracle learning-rate sweep flatter online LoRA, and is a rigorous head-to-head a publishable question?**
It flatters every method tuned that way, including the baselines on the frozen side and the adapter across its versions. In the repository's own tables a rule that uses only the first phase of the stream already excludes the collapsing rate. The head-to-head across all the axes is, as far as two literature searches found, unpublished for language-model classifiers, so the question is open and publishable. Whether it reaches a main track depends on the answer and on the streams.

**2. If an anchored ridge head matched or beat causally tuned online LoRA on four or five real chronological shifts, with the boundary and layer analyses, would that be a main-track paper?**
It could be, as an empirical study in the line of Hammoud et al. and Ghunaim et al. (CVPR 2023), which were accepted for showing that simple baselines and fair evaluation change the ranking. I will not put a probability on it. The conditions are:

1. Streams with real timestamps, none used in development, each reported next to a label-only baseline.
2. One causal tuning rule for all methods.
3. The headline is whichever method wins, including recalibration or nearest neighbours.
4. Uncertainty estimated from the data.
5. A prediction, registered in advance, of which streams a frozen head suffices on, then tested. This is the part with scientific content beyond a ranking.
6. Costs, including unlearning at equal exactness, measured on one serving stack.

Without the first and fifth it is a replication of RanPAC and F-OAL in text, which is a workshop or TMLR paper.

**3. The single biggest trap?**
The setting. The repository has not shown that the problem exists in the form the paper needs: a frozen neural classifier, real drift over time, and labels arriving densely enough to track it. Three things follow.

- When the tabular work moved from development streams to unseen ones, the gains shrank or reversed. Wild-Time reports that on real temporal shift "Existing methods are unable to close this gap". Expect the same.
- Where labels come from decides everything. Guardrails and routers receive sparse, delayed and selective feedback. With few labels the task is few-shot learning, and the adapter's streaming machinery has nothing to do. With many labels, periodic retraining is the incumbent: the remedy in JailbreaksOverTime is "Retraining our detection model weekly using its own labels".
- The frozen reference is again miscalibrated to the point of being worse than a constant: zero-shot Qwen2.5-1.5B scores a loss of 1.54 on three classes (a uniform guess scores 1.10), and in the open PR #24 the 3B model scores 2.84 to 2.99 on a binary task (a coin flip scores 0.69). Poor default calibration of zero-shot classifiers is well documented (Zhao et al., ICML 2021; Zhou et al., ICLR 2024). On that binary stream, after recalibration the model's loss is 0.246, where a constant prediction at the 7.55% base rate would score 0.268 and the adapter scores 0.234. Gains measured from the uncalibrated reference repeat the tabular paper's central error.

## 9. On the return-on-investment table

The acceptance probabilities have no stated basis and I will not counter them with my own. What can be said:

- **Path A (polish the current drafts):** agreed, drop it.
- **Path B (the tabular diagnostic paper):** this is the only path the current evidence supports. TMLR's criteria, that claims are supported and of interest to some audience, fit it. It needs the TabReD experiments built and has to position itself against online Platt scaling (Gupta & Ramdas, ICML 2023), which already owns the main mechanism.
- **Path C (frozen heads against online LoRA):** worth the redesigned test. Go in expecting the simple baselines to take most of the gain, and be prepared for that to be the paper or for there to be none.
- **Path D (early stopping and routing):** the repository's own gate failed after the response was written.

## 10. Recommendations

1. **Stop merging and freeze a commit.** No further method changes until an evaluation on untouched data has been run by someone else.
2. **Write Path B.**
3. **Run the section 7 test for Path C** before any drafting, and delete the paper proposal in PR #24 until it has.
4. **Remove the word "law" from the codebase**, including the merged version, until a registered prediction survives on about ten models.
5. **Retire the claims about LoRA serving and unlearning** in their current form, and replace them with measured costs.

## Limits of this reply

- **Literature.** Two delegated web searches opened a primary record for every work cited and returned verbatim quotes. I had six fetched again as a check: DuoCL, OCRR, kNNGuard, Quan et al., Lee et al. and the vLLM documentation. All six exist as described. Two abstracts lacked a detail attributed to them: the DuoCL abstract does not name LoRA, so I had its tables read out verbatim, and the OCRR abstract does not describe its memory method as nearest neighbours, so I do not call it that. The descriptions of CaMiT, FlyPrompt and PACE, and the statement that the last layer is best for output-level shifts in Lee et al., are as the delegated read reported them. Everything dated after June 2026 is outside my own knowledge. Papyan et al. (2020) is cited from memory. A search not finding a paper does not show it is absent, and one search reported that part of its arXiv sweep was rate-limited.
- **Repository.** I read the parts of PRs #23 to #26 that bear on the response and did not read #27 or #28. Apart from eviction, nothing in them was rerun; the GPU experiments could not be. The eviction check used synthetic embeddings on CPU.
- **Single runs.** Every repository number quoted here is one run at one seed, including the ones I use against the response.
- **Corrections to the report.** Its header lists PRs #20 and #22 as open; they are merged. Its section 6 unlearning row is superseded for the neural adapter, as described in section 1.

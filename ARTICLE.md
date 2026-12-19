# When Does Confidence Fine-Tuning Improve the Predictions We Actually Deliver?

*Working outline for a first-person article, roughly 2,000 words. Keep the numbers below as anchors. Replace the writing prompts with your own recollections.*

## 1. The model was right half the time. Its average confidence was 15%.

*Opening, 150 words.*

- Open with the first counterexample. In a noisy CIFAR-100 replay, my information-matching classifier got **50.85%** right while assigning its chosen class **15.47%** confidence on average across 2,000 examples. On 10,000 clean examples the corresponding numbers were 63.24% and 59.07%.
- Explain why the direction surprised you. You set out to fix overconfidence and found severe underconfidence.
- Add your own memory of what you expected the first time you saw the scores. Keep this a motivating observation. The early checkpoints had different learning rates, so this comparison cannot isolate a training effect.

[Source rows IM/clean and IM/noise](evidence/early/replay.csv)

## 2. Why removing information seemed like a sensible teacher

*Intuition and one equation, 220 words.*

Sketch the original approach. Compare an image with a damaged copy, estimate how much pixel information survives, and use that to soften the target. Explain why the idea was attractive for ordinary training and cheap deployment.

Give the reader two equally large deletions, a patch of sky and the only visible species marking on a bird. Then ask what happens when the erased detail was misleading.

For a channel that sees X and has no extra access to Y, write

$$H(Y\mid Z)-H(Y\mid X)=I(Y;X\mid Z)\ge 0.$$

Explain the averaging in plain language. For two equally probable hidden states with class probabilities 1.0 and 0.6, removing the distinguishing detail produces 0.8. The same operation moves confidence in opposite directions. A pixel dependence score cannot tell us which change is appropriate.

*Fill in one example from your own original use case. What exactly did the user need to know?*

## 3. Attention found a region that mattered. Why didn't that solve confidence?

*The encouraging result and its limit, 200 words.*

- Sketch the 96×96 square on a 224×224 crop. Pair images and swap the locations of their most attended squares. This keeps the position distribution identical.
- On 3,200 held-out images, ViT accuracy was **77.63% with swapped masks and 72.72% with targeted masks**. ResNet, using ViT's map, went from 76.97% to 72.66%.
- The intervention located something both models relied on. But the probability correction built from high-attention deletions failed to beat the matched control. Compare the pooled fixed-answer losses for ViT, 0.399917 versus 0.399912.
- End on the gap between knowing which part of the image matters and knowing how likely the answer is to be correct.

[Attention evidence](evidence/early/summary.csv) · [Earlier work on attention-guided masking](https://avrithis.net/data/pub/pdf/conf/C125.eccv22.attmask.pdf)

## 4. The result I almost overinterpreted

*Make this the turning point, 220 words.*

On images reduced to 28×28 and reconstructed, one correction to ResNet's existing weights raised accuracy from 21.3% to 29.9%. When keeping only its most confident half, accuracy went from **33.0% to 47.9%**. But it still reported 37.3% average confidence for 29.9% accuracy. It also changed 53.36% of its answers.

Give the reader three questions to carry through the rest of the article.

1. Does the updated model assign a better probability to the **original answer**?
2. How reliable is the **answer the updated model now selects**?
3. Is the **whole system** better at its task?

Use one imaginary example where a detector lowers one box's score and another box wins. Label the example as illustrative. Explain how choosing which errors to avoid can matter even when neither model is perfectly calibrated.

[Winner metrics](evidence/early/winner.csv) · [Answer changes](evidence/early/fresh_scores.csv)

## 5. What does 90% mean for a bounding box?

*Method, 240 words.*

Describe a pedestrian detected with the right class but an imprecise box. Draw a loose and a tight box. A duplicate may be a false positive even if it overlaps the person.

- Define correctness using class, one-to-one matching and an overlap threshold. Show how a detection passing seven of ten applicable criteria earns a target of 0.7. This fraction measures success under a uniform threshold policy. Predicting mAP is a different problem.
- Describe direct correctness fitting in one paragraph. Freeze the original proposals, estimate how their errors would change the existing classifier weights, and fit a few coefficients on separate images with binary cross-entropy. The resulting layer has the original shape.
- Introduce the simpler competitors. YOLO gets a common scale and offset. DETR gets a scale and a separate adjustment to the no-object score. Ask whether anything more complicated earns its keep.

[Weight update](experiments/detect.py) · [Calibration baselines](https://arxiv.org/abs/2405.20459)

## 6. The test that changed my mind

*Main evidence, 320 words.*

Explain that the strongest early detector results scored one proposal per image. The full test included empty scenes, crowds, duplicates and every retained detection. Of 5,000 COCO validation images, 2,000 were used for fitting, 500 for model selection and 2,500 for evaluation. This benchmark had been explored before.

| Model | Original mAP | Direct | Direct + offset | Simple |
|---|---:|---:|---:|---:|
| DETR-R50 | 41.241 | 41.299 | 41.229 | 41.250 |
| YOLO11n | 39.318 | 39.289 | 39.292 | 39.318 |

The validation rule selected direct + offset on both. Both lost a little mAP on held-out data. Explain why a small decrease still mattered under your strict preservation requirement. Don't present these point differences as statistically significant.

**Use this contrast as the centerpiece.** For YOLO, direct fitting lowered log loss on the frozen proposals from 0.11951 to 0.11772. Once it chose its own detections, loss was 0.12043. The population of detections changed. This does not mean every box got worse.

Add the strongest counterargument. On DETR, direct improved mAP, but its fixed-answer loss of 0.08048 was effectively matched by the simple control at 0.08041. A more expensive geometry-aware baseline reached 0.07795.

[Independent AP check](evidence/official.csv) · [Fixed and delivered outcomes](evidence/det_scores.csv) · [Stronger baselines](evidence/controls.csv)

## 7. A ranking lesson hiding inside softmax

*Optional technical sidebar, 150 words.*

Compare the three-class distributions (0.60, 0.39, 0.01) and (0.60, 0.20, 0.20). Doubling logits squares and renormalizes probabilities. The winning scores become approximately 0.703 and 0.818. Preserving each winner leaves room for the ranking across examples to change.

A common increasing sigmoid transformation preserves score ordering in exact arithmetic if the cutoff is mapped consistently. State the assumptions about unchanged boxes, ties and selection. Separate the absence of added neural operations from the cost of fitting or changes to downstream suppression.

[Suppression check](evidence/preclip.csv)

## 8. The language model learned something much narrower than I hoped

*Transfer test, 260 words.*

![Changes in detector mAP and fixed-answer log loss](evidence/comparison.png)

*Suggested caption.* Positive values are better. The two panels answer different questions. Detector mAP is relative to the original model. Fixed-answer log loss is relative to temperature scaling fitted for that event.

Give classification one paragraph. ViT's fixed-answer loss improved 1.04% on ImageNet. The advantage disappeared across 10,000 ImageNetV2 images. ResNet's small gain also disappeared.

Then tell the language story. GPT-2 and DistilGPT-2 improved about 6% on WikiText-2 but lost 10.36% and 8.93% respectively on AG News. This was next-token prediction, not factual question answering.

The revealing split was whether the **originally predicted token contained a letter**. GPT-2 WikiText loss went from 0.506 to 0.376 on no-letter predictions, while letter-bearing predictions stayed near 0.475. On news the first group went from 0.518 to 0.771. This exploratory result is consistent with sensitivity to corpus conventions. Digits and whitespace are in that group too. Avoid claiming punctuation alone caused it.

[Transfer metrics](evidence/general.csv) · [Matched CE control](evidence/matched.csv) · [Token breakdown](evidence/tokens.csv)

## 9. What I would claim today

*Prior work and conclusion, 220 words.*

Acknowledge [RCPT](https://arxiv.org/abs/2612.05020). It already trains native detector confidence using correctness supervision without adding inference operations. It considers alternative detection paths. We used one frozen path and did not reproduce RCPT. Write about what you learned and avoid claiming priority.

Return to the 15.47% opening. Explain how the question changed for you. What decision would someone make differently because the network says 90%? Correctness, localization, human agreement and familiarity are distinct events. Mention medicine only as motivation. We evaluated no patients or clinical decisions.

*Fill in your personal conclusion.* Which result would have convinced you a year ago, and which extra test would you insist on today?

*Possible closing line.* “I used to ask how confident the network was. Now I ask what, exactly, its confidence is a probability of, and whether that is still the answer someone will receive.”

## Before publishing

- Keep the headline numbers attached to their populations and comparators. Use percentage points for accuracy and mAP changes, relative percentages for loss reductions.
- Include the negative results that changed the interpretation. The supporting CSVs intentionally retain comparison arms.
- Link the [figure PDF](evidence/comparison.pdf) and the [experimental code](experiments). Describe this as an exploratory study on one detector split with related language models. No universal guarantee follows.

# Output generator

Turns a draft, the rules it may break and the open petitions it may repeat into advice.

`suggestions.py` builds one prompt per problem from the draft's title, background and details and the similar petitions, and checks every answer. `model.py` runs the model (beam search with 4 beams, no sampling, so the same draft gets the same advice). `advice.py` puts the reply together.

The model is `google/flan-t5-base` fine-tuned for this task, in `models/flan-t5-petitions/`. If its answer fails a check, the fixed wording for that rule is shown instead. Every suggestion carries a `source`, `model` or `template`, and the website says which it is. The checks refuse text that gives orders, swears or is not about the draft, and example titles that repeat the original, break the same rule or name the person in a defamatory draft.

## Training data

`dataset/recommendations/targets.jsonl` holds 1,769 suggestions for petitions in the gold set. **Claude wrote them, not people**, following `writing_guide.md`. The writers saw the annotator's reason for the label; the model never does.

- 1,654 pairs train the model and 115 validate it, up to 130 and 10 per problem (the 12 rules and duplicates).
- 115 more pairs are the test set. They have no written suggestion.
- No petition is in more than one split. Validation and test hold only real petitions; training also has synthetic ones for rare rules.
- 17 drafts with nothing to work from (keyboard mashing, bare adverts) were left out.

Training used AdamW at 3e-4, 2 pairs per batch with 8 accumulated, in 32-bit. On a MacBook Air M5 with 16 GB it took 33 minutes and 4.8 GB of GPU memory. Validation loss was lowest after epoch 4 (1.644) and training stopped after epoch 6.

## Results

On the 115 test pairs, `python -m scripts.evaluate_generator`:

| | flan-t5-base, not fine-tuned | Trained on 780 pairs | Trained on 1,654 pairs (used) |
| --- | --- | --- | --- |
| Answers refused, so fixed wording is shown | 100% | 5.2% | **1.7%** |
| Suggestion is closest to its own draft, of all test drafts | 2.6% | 86.1% | **87.8%** |
| Usable, of 40 read | not read | 19 | **23** |

The second row compares embeddings (`nomic-embed-text`). For the untrained model it scores the fixed wording that replaced its answers.

"Usable" means the explanation is right and the example title is sensible, on the subject and not self-contradictory. Claude judged the same 40 random test pairs for both models, knowing which model wrote them. No person has rated them, and 19 against 23 of 40 could be chance.

## Limits

- **About four in ten suggestions are not usable**, although almost all pass the checks. The explanation is usually right and the example title is what fails.
- **An example title can say the opposite of what the author wants.** For a draft against showing calories on menus, the model suggested 'Require food labels to show calorie counts on meals'. The checks cannot catch this.
- It may name the wrong public body, or say a swear word is somewhere it is not.
- More examples helped only a little. A larger model would probably help more.

Have people rate a sample before relying on the advice or reporting its quality.

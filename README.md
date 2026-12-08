# Fundamentals of LLMs — Assignment 1

Lorela Spahiu

I trained a small GPT and compared the SiLU baseline with a variant that uses GELU in the feed-forward gate.

- [Word report](Assignment_1_Report.docx)
- [Training comparison plot](comparison.png)
- [Hugging Face models](https://huggingface.co/lorelaela/llm-assignment1)
- Verified revision `d8fc6c3e087151b765c22b5b077e8c9a55a9767e`
- [Upload receipt](a1-receipt.json)

## Reproduce the experiment

Run the commands below from this repository's root. Use Python 3.12 with PyTorch
and the dependencies in `assignment1/code/requirements.txt`.

Follow the [course setup guide](https://ruggsea.github.io/fundamentals-of-llms-course/practicals/setup.md)
and the [assignment data preparation instructions](assignment1/assignment.md).
I used validation fraction `0.01`, split seed `0`, and one shared BPE tokenizer
with a vocabulary of 4,096 tokens. The prepared laptop and full datasets go in
`data/a1/laptop` and `data/a1/final`, respectively.

```bash
PYTHONPATH=assignment1/code python -m pytest assignment1/tests -q

python assignment1/code/train.py --config assignment1/configs/laptop.json \
  --data data/a1/laptop --out runs/laptop-baseline --device cpu

python assignment1/code/train.py --config assignment1/configs/laptop.json \
  --data data/a1/laptop --out runs/laptop-variant --device cpu --activation gelu
```

For the full runs, transfer the code and prepared `data/a1/final` directory
to GSC1. With the course environment set up there, run:

```bash
mkdir -p logs
sbatch assignment1/train.sbatch data/a1/final runs/a1-baseline
sbatch assignment1/train.sbatch data/a1/final runs/a1-variant --activation gelu

python assignment1/code/tools.py plot-runs \
  runs/a1-baseline runs/a1-variant --out comparison.png
```

## Student tests

All three are in `assignment1/tests/test_student.py`.

| Test | Expected behavior | Bug it catches | What it could miss |
|---|---|---|---|
| Causal attention | Changing future tokens leaves earlier logits unchanged. | A missing causal mask. | A mask that blocks too much past context. |
| Ignored targets | Loss matches the calculation over targets other than `-100`. | Including ignored positions in the loss. | Incorrect next-token target shifting. |
| GELU gate | The block output matches the calculation with GELU. | Using SiLU when GELU is selected. | A bug specific to the SiLU branch. |

### Deliberate bug demonstration

I temporarily commented out the causal mask in `assignment1/code/model.py`:

```diff
-        scores = scores.masked_fill(future, float("-inf"))
+        # scores = scores.masked_fill(future, float("-inf"))
```

The test failed because changing the future tokens changed all 64 earlier logits
it compared. I restored the line and reran the same test. It passed.

- [Failing output with the bug](causal-test-failing.txt)
- [Passing output after the fix](causal-test-passing.txt)

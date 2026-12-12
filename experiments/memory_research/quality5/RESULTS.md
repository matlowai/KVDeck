# Five Python problems · Did the code work?

**KVDeck passed all five problems after the evaluator extracted code from three Markdown replies. Stock Flare passed four and returned plain Python every time.** Which matters more depends on whether the receiving program can extract code before using it.

## Three questions about the same five answers

| Setup | Python as returned | Worked as returned | Worked after allowing a code box |
|---|---:|---:|---:|
| Stock Flare | 5/5 | 4/5 | 4/5 |
| Custom Flare, text | 3/5 | 2/5 | 3/5 |
| Custom Flare, KVDeck | 2/5 | 2/5 | 5/5 |

**Python as returned** was previously labeled “raw module.” A module here is one Python file. We asked Python to read the entire reply as source code without editing it. This checks syntax. A file can pass this check and still produce the wrong answer.

**Worked as returned** counts only replies that were already Python and passed every hidden test under the original judge. This is the most relevant column for a program that saves the whole reply directly into a file.

**Worked after allowing a code box** also accepts a single clearly identifiable Markdown code block. The judge extracts its contents and runs the same tests. No code inside the block is repaired. The column includes the answers that already worked.

### Try the difference

A reply consisting only of `def solve(x): return x + 1` is already Python. Now suppose the reply literally contains the following three lines.

~~~~text
```python
def solve(x): return x + 1
```
~~~~

The first and last lines help a chat app display the code. Python rejects the backticks. Remove just those two lines and the function returns 3 for input 2. This explains how the same answer can fail a formatting check but pass a behavior test. This example illustrates the scoring rule and was not a benchmark task.

## What each setup received

- **Stock Flare (S)** ran the official NVIDIA v0.7.4 release with the problem as text.
- **Custom Flare, text (C)** ran our modified server with the same text request. The server also loaded our LoRA, a small set of learned changes to the model, at scale 0.35.
- **Custom Flare, KVDeck (D)** used that same modified server and adapter. Instead of placing the problem directly in the request, the server attached previously computed key and value tensors. These are the internal records the model uses to attend to earlier text.

All three used the same single-GPU WARMIND Qwen4 model file. The two text configurations had identical request hashes and matching prompt lengths for all five questions. The comparison mixes server version, adapter and input layout. It cannot identify which individual change caused a score difference.

## Hidden test results by problem

| Problem | Stock Flare | Custom text | KVDeck |
|---|---:|---:|---:|
| Divide signed cents fairly | 124/124 | 124/124 | 124/124 |
| Apply simultaneous text edits | 125/125 | Invalid Python | 125/125 |
| Schedule tasks with dependencies | 123/123 | 123/123 | 123/123 |
| Choose a route with transfer rules | 125/125 | Judge blocked | 125/125 |
| Choose jobs under a budget | 117/124 | 124/124 | 124/124 |

A hidden test is an input and expected output the model never saw. Each problem counts once. Passing 124 of 125 checks still fails that problem. The 621 checks are examples within five problems, not 621 independent tasks.

- **Invalid Python** means the response could not be loaded. No behavior tests ran for that answer.
- **Judge blocked** means the original isolated runner refused a legitimate list-sorting idiom before executing it. The original scoring gave no credit. A [separate compatibility check](REVIEW.md) accepted that idiom for list sorting, and the unchanged answer passed 125/125. This raises custom text to four problems after extraction, or three if only plain Python counts.
- **117/124** means the solution ran but gave seven wrong answers. The stock implementation picked the larger job ID on an exact tie. The task called for the smaller one.

## How much did each answer generate?

| Setup | Checks credited | Average output tokens | Largest output | Responses cut short |
|---|---:|---:|---:|---:|
| Stock Flare | 614/621 | 21,911.0 | 66,319 | 0 |
| Custom Flare, text | 371/621 | 24,301.4 | 66,327 | 0 |
| Custom Flare, KVDeck | 621/621 | 17,574.6 | 53,169 | 0 |

A token is a unit the model processes, often part of a word. Average and largest output are the engine’s completion counts including reasoning tokens, also called MeanGen and MaxGen. A cutoff means the response hit its output limit. The separate 65,536-token reasoning allowance can be reached even when the final response finishes within the overall 69,632-token limit.

Each setup got one attempt per problem with a fixed seed of 42 and greedy decoding, which chooses the highest-scoring next token. The custom loop-breaker option was omitted throughout. Two requests had more server input work than their response receipts explained. We kept their answers for correctness scoring and draw no timing or cost conclusion.

## How we checked the judge

The [questions](questions.py) and [test generator](cases.py) were frozen before generation. The model code ran inside an isolated process without the expected answers or network access. Changing an input argument counted as a failure. Five independently written reference solutions passed, and five deliberately incorrect versions each failed at least one test.

These results cover five original problems. They are separate from the [12-issue edit test](../repairs/STOCK_074.md), which checked whether edits applied and matched a reference code structure without running them. Neither experiment establishes general superiority or release readiness.
